#include <Servo.h>
#include <EEPROM.h>
#include <avr/interrupt.h>

// =====================================================
// MEXERINGHOY
// L298N + DUAL LM393 ENCODERS + 4 SERVOS + HC-SR04 (pickup gate, EEPROM)
// =====================================================

// =====================================================
// L298N PIN ASSIGNMENTS
// =====================================================

const byte ENA = 5;
const byte IN1 = 4;
const byte IN2 = 7;

const byte IN3 = 8;
const byte IN4 = 10;
const byte ENB = 6;

// =====================================================
// ENCODER & WHEEL PHYSICAL SPECS
// =====================================================

// Left encoder DO -> D2 (INT0)
const byte LEFT_ENCODER_PIN = 2;

// Right encoder DO -> D9 (PCINT1)
const byte RIGHT_ENCODER_PIN = 9;

const int ENCODER_PULSES_PER_REV = 20;

// Change this to your actual wheel diameter in meters (0.065 = 65mm standard yellow TT wheel)
const float WHEEL_DIAMETER_M = 0.065;
const float WHEEL_CIRCUMFERENCE_M = 3.14159265 * WHEEL_DIAMETER_M;

// =====================================================
// SERVO PIN ASSIGNMENTS
// =====================================================

const byte SERVO_PINS[4] = {
  13, // Base
  12, // Shoulder
  11, // Elbow / Arm
  3   // Gripper
};

Servo armServos[4];

int servoAngles[4] = {90, 45, 0, 90};

const int servoMin[4] = {0, 45, 0, 45};
const int servoMax[4] = {180, 135, 180, 135};

// =====================================================
// HC-SR04 ULTRASONIC SENSOR (A0 / A1) & PICKUP GATE (default 3.7 cm)
// =====================================================

const byte TRIG_PIN = A0;
const byte ECHO_PIN = A1;

// Pickup gate: READY_TO_PICKUP when the (calibrated) distance is within
// pickupTargetCm +/- pickupToleranceCm. Defaults below; the app can change
// them (UGATE command) and they are stored in EEPROM.
float pickupTargetCm = 3.7;
float pickupToleranceCm = 0.4;
const unsigned long ULTRASONIC_INTERVAL_MS = 60;

unsigned long lastPingTime = 0;
float distSamples[3] = {999.0, 999.0, 999.0};
byte distSampleIdx = 0;
float currentDistanceCm = 999.0;
bool readyToPickup = false;
float lastRawCm = 999.0;

// Ruler calibration: actual_cm = raw_cm * calScale + calOffset.
// Set from the app (UCAL command), stored in EEPROM so it survives power-off.
const int UCAL_EEPROM_ADDR = 0;
const unsigned long UCAL_MAGIC = 0x55CA1B01UL;
float calScale = 1.0;
float calOffset = 0.0;

const int UGATE_EEPROM_ADDR = 16;
const unsigned long UGATE_MAGIC = 0x6A7E0001UL;

// =====================================================
// MOTOR SPEED CONTROL SETTINGS
// =====================================================

const float MAX_TARGET_RPM = 110.0; // RPM at full PWM (255)

const float KP = 0.85;
const float KI = 0.20;

const unsigned long CONTROL_INTERVAL_MS = 250; // 4 Hz telemetry & PI update
const unsigned long DRIVE_TIMEOUT_MS = 450;

const float FILTER_ALPHA = 0.45;

// =====================================================
// STRAIGHT-LINE (WHEEL SYNC) CONTROL
// =====================================================
// Driving straight = both wheels travel the same distance. Instead of
// trusting each wheel's speed (only a few encoder pulses per 250 ms), the
// controller compares the two wheels' TOTAL pulse counts since the command
// started and shifts power from the wheel that is ahead to the one behind.
// For curves it keeps the commanded left:right ratio instead.
// The steady power difference each direction needs (motor imbalance) is
// learned and remembered, so every new drive starts already corrected.

const unsigned long SYNC_INTERVAL_MS = 20;
const float SYNC_KP = 6.0;          // PWM per pulse of difference
const float SYNC_KI = 2.0;          // PWM per pulse-second (learns imbalance)
const float SYNC_BIAS_MAX = 45.0;   // learned imbalance limit (PWM)
const float SYNC_CORR_MAX = 60.0;   // total correction limit (PWM)

// Straight-line trim. Equal pulse counts only mean "straight" if both wheels
// cover the same ground per pulse; a slightly bigger/softer tyre or an encoder
// disc that sits differently makes the robot curve even though the counts
// match. strimPct shifts the target: positive = left wheel must turn MORE
// (fixes a drift to the LEFT), negative fixes a drift to the right.
// Set with STRIM,<percent> (-10..10), stored in EEPROM.
float strimPct = 0.0;
const int STRIM_EEPROM_ADDR = 32;
const unsigned long STRIM_MAGIC = 0x57A10001UL;

// Learned straight-line bias (4 floats) saved across power-cycles.
// Layout: magic (4 bytes) then syncBias[0..3]. The magic is written last,
// so an interrupted save is ignored on the next boot.
const int SBIAS_EEPROM_ADDR = 40;
const unsigned long SBIAS_MAGIC = 0x5B1A5001UL;
const float SBIAS_SAVE_DELTA = 0.5;   // only write EEPROM if a bias moved this much

// LM393 boards can produce a burst of edges at one slot edge (slow speeds).
// Real pulses are >= ~15 ms apart even at full speed, so ignore anything
// closer together than this.
const unsigned long ENCODER_DEBOUNCE_US = 4000;

// Overall-speed help from the encoders (both wheels together), capped so the
// robot isn't faster than before for a given power (the app's slow ball
// approach is tuned for that) but still gets going at low power.
const float SPEED_BOOST_MAX = 15.0;   // PWM; 0 = pure open loop

// Left spin (left wheel reverse, right forward) turned the robot about 2.6x
// as far per tap as a right spin in the recordings. Scale left-spin power down
// so the two directions feel alike. Never goes below SPIN_LEFT_MIN_PWM (below
// that the motors only whine), so a minimum left spin is not stalled.
const float SPIN_LEFT_SCALE = 0.75;
const int SPIN_LEFT_MIN_PWM = 115;

// =====================================================
// ENCODER VARIABLES
// =====================================================

volatile unsigned long leftPulseCount = 0;
volatile unsigned long rightPulseCount = 0;

volatile bool previousRightEncoderState = HIGH;

// Running totals for wheel sync (never cleared by the speed loop)
volatile unsigned long leftTotal = 0;
volatile unsigned long rightTotal = 0;
volatile unsigned long lastLeftEdgeUs = 0;
volatile unsigned long lastRightEdgeUs = 0;

// =====================================================
// SPEED CONTROL VARIABLES
// =====================================================

float leftRPM = 0.0;
float rightRPM = 0.0;

float leftIntegral = 0.0;
float rightIntegral = 0.0;

bool rpmInitialized = false;

int baseLeftPWM = 0;
int baseRightPWM = 0;

int leftDirection = 0;
int rightDirection = 0;

unsigned long lastControlTime = 0;
unsigned long lastDriveCommandMs = 0;

bool motorsActive = false;

// Common-mode speed correction (same for both wheels)
float speedIntegral = 0.0;
float commonCorr = 0.0;

// Wheel sync state
unsigned long segLeftStart = 0;
unsigned long segRightStart = 0;
float syncCorr = 0.0;
float syncBias[4] = {0.0, 0.0, 0.0, 0.0};   // fwd, reverse, spin left, spin right
int syncMode = -1;                          // -1 = no sync (one wheel stopped)
unsigned long lastSyncTime = 0;

// =====================================================
// SERIAL VARIABLES
// =====================================================

String inputLine = "";

// =====================================================
// ENCODER INTERRUPTS
// =====================================================

// Left encoder: D2 / INT0
void leftEncoderISR() {
  unsigned long now = micros();
  if (now - lastLeftEdgeUs < ENCODER_DEBOUNCE_US) {
    return;
  }
  lastLeftEdgeUs = now;
  leftPulseCount++;
  leftTotal++;
}

// Right encoder: D9 / PB1 / PCINT1
ISR(PCINT0_vect) {
  bool currentState = (PINB & _BV(PB1));
  if (previousRightEncoderState == HIGH && currentState == LOW) {
    unsigned long now = micros();
    if (now - lastRightEdgeUs >= ENCODER_DEBOUNCE_US) {
      lastRightEdgeUs = now;
      rightPulseCount++;
      rightTotal++;
    }
  }
  previousRightEncoderState = currentState;
}

// =====================================================
// TELEMETRY HELPER
// =====================================================

void sendSpeedTelemetry(float lRPM, float rRPM) {
  float avgRPM = (lRPM + rRPM) * 0.5;
  float speedMPS = (avgRPM * WHEEL_CIRCUMFERENCE_M) / 60.0;

  // Format: SPD,<leftRPM>,<rightRPM>,<avgRPM>,<speedMPS>
  Serial.print(F("SPD,"));
  Serial.print(lRPM, 1);
  Serial.print(',');
  Serial.print(rRPM, 1);
  Serial.print(',');
  Serial.print(avgRPM, 1);
  Serial.print(',');
  Serial.println(speedMPS, 2);
}

// =====================================================
// L298N MOTOR CONTROL
// =====================================================

void driveOneMotor(
  int speedValue,
  byte enablePin,
  byte directionPin1,
  byte directionPin2
) {
  speedValue = constrain(speedValue, -255, 255);

  if (speedValue > 0) {
    digitalWrite(directionPin1, HIGH);
    digitalWrite(directionPin2, LOW);
  }
  else if (speedValue < 0) {
    digitalWrite(directionPin1, LOW);
    digitalWrite(directionPin2, HIGH);
  }
  else {
    digitalWrite(directionPin1, LOW);
    digitalWrite(directionPin2, LOW);
  }

  analogWrite(enablePin, abs(speedValue));
}

// =====================================================
// SPEED CONTROLLER RESET
// =====================================================

void startSyncSegment() {
  noInterrupts();
  segLeftStart = leftTotal;
  segRightStart = rightTotal;
  interrupts();
  // Start from the learned imbalance for this direction
  syncCorr = (syncMode >= 0) ? syncBias[syncMode] : 0.0;
  lastSyncTime = millis();
}

int syncModeFor(int lDir, int rDir) {
  if (lDir > 0 && rDir > 0) return 0;
  if (lDir < 0 && rDir < 0) return 1;
  if (lDir < 0 && rDir > 0) return 2;
  if (lDir > 0 && rDir < 0) return 3;
  return -1;
}

// Write base power + corrections to the motors. If one wheel would exceed
// full power, the other is lowered instead so the difference is kept.
void applyMotorOutputs() {
  float corr = (syncMode >= 0) ? syncCorr : 0.0;
  float l = baseLeftPWM + commonCorr - corr;
  float r = baseRightPWM + commonCorr + corr;
  if (l > 255.0) { r -= (l - 255.0); l = 255.0; }
  if (r > 255.0) { l -= (r - 255.0); r = 255.0; }
  int li = constrain((int)(l + 0.5), 0, 255);
  int ri = constrain((int)(r + 0.5), 0, 255);
  driveOneMotor(leftDirection * li, ENA, IN1, IN2);
  driveOneMotor(rightDirection * ri, ENB, IN3, IN4);
}

void resetSpeedController() {
  leftIntegral = 0.0;
  rightIntegral = 0.0;
  speedIntegral = 0.0;
  commonCorr = 0.0;

  leftRPM = 0.0;
  rightRPM = 0.0;

  rpmInitialized = false;

  noInterrupts();
  leftPulseCount = 0;
  rightPulseCount = 0;
  interrupts();
}

// =====================================================
// STOP MOTORS
// =====================================================

void stopMotors() {
  driveOneMotor(0, ENA, IN1, IN2);
  driveOneMotor(0, ENB, IN3, IN4);

  bool wasActive = motorsActive;
  motorsActive = false;

  baseLeftPWM = 0;
  baseRightPWM = 0;

  resetSpeedController();
  lastDriveCommandMs = millis();

  if (wasActive) {
    sendSpeedTelemetry(0.0, 0.0);
    saveSyncBias();   // keep what was learned for the next boot
  }
}

// =====================================================
// DRIVE MOTORS
// =====================================================

void driveMotors(int leftSpeed, int rightSpeed) {
  leftSpeed = constrain(leftSpeed, -255, 255);
  rightSpeed = constrain(rightSpeed, -255, 255);

  // Hardware safety lock: block forward driving at or inside the pickup window
  // (Allows reversing or pivoting in place to back out if TOO_CLOSE)
  bool atOrPastTarget = (currentDistanceCm <= (pickupTargetCm + pickupToleranceCm));
  if (atOrPastTarget && leftSpeed > 0 && rightSpeed > 0) {
    stopMotors();
    return;
  }

  int newLeftDir = (leftSpeed > 0) - (leftSpeed < 0);
  int newRightDir = (rightSpeed > 0) - (rightSpeed < 0);

  if (newLeftDir == 0 && newRightDir == 0) {
    stopMotors();
    return;
  }

  int newLeftPWM = abs(leftSpeed);
  int newRightPWM = abs(rightSpeed);

  // Spin left: scale power down (see SPIN_LEFT_SCALE), keeping the motor start floor.
  if (newLeftDir < 0 && newRightDir > 0 && newLeftPWM > 0) {
    int scaled = (int)(newLeftPWM * SPIN_LEFT_SCALE + 0.5);
    newLeftPWM = max(min(newLeftPWM, SPIN_LEFT_MIN_PWM), scaled);
    newRightPWM = max(min(newRightPWM, SPIN_LEFT_MIN_PWM), (int)(newRightPWM * SPIN_LEFT_SCALE + 0.5));
  }

  bool directionChanged = (!motorsActive || newLeftDir != leftDirection || newRightDir != rightDirection);

  // Only reset PI history if direction reversed or starting from standstill
  if (directionChanged) {
    resetSpeedController();
    lastControlTime = millis();
  }

  // A new wheel ratio (steering changed) starts a new sync segment. The app
  // repeats the same command every ~120 ms: that must NOT throw away the
  // corrections already made (the old code reset the power every command).
  long ratioDiff = (long)newLeftPWM * baseRightPWM - (long)newRightPWM * baseLeftPWM;
  long ratioScale = (long)max(newLeftPWM, newRightPWM) * max(max(baseLeftPWM, baseRightPWM), 1);
  bool ratioChanged = labs(ratioDiff) * 100L > ratioScale * 3L;   // > ~3 %

  leftDirection = newLeftDir;
  rightDirection = newRightDir;

  baseLeftPWM = newLeftPWM;
  baseRightPWM = newRightPWM;

  motorsActive = true;

  if (directionChanged || ratioChanged) {
    syncMode = (baseLeftPWM > 0 && baseRightPWM > 0) ? syncModeFor(leftDirection, rightDirection) : -1;
    startSyncSegment();
  }

  applyMotorOutputs();

  lastDriveCommandMs = millis();
}

// =====================================================
// ULTRASONIC DISTANCE & PICKUP INDICATOR
// =====================================================

float readRawUltrasonicCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  // 12ms timeout (~200cm max) keeps loop non-blocking for encoders & serial
  unsigned long duration = pulseIn(ECHO_PIN, HIGH, 12000);
  if (duration == 0) {
    return 999.0;
  }
  return (duration * 0.0343) / 2.0;
}

void loadUltrasonicCalibration() {
  unsigned long magic;
  EEPROM.get(UCAL_EEPROM_ADDR, magic);
  if (magic != UCAL_MAGIC) {
    return;
  }
  float sc, of;
  EEPROM.get(UCAL_EEPROM_ADDR + 4, sc);
  EEPROM.get(UCAL_EEPROM_ADDR + 8, of);
  if (sc >= 0.5 && sc <= 1.5 && of >= -5.0 && of <= 5.0) {
    calScale = sc;
    calOffset = of;
  }
}

void loadPickupGate() {
  unsigned long magic;
  EEPROM.get(UGATE_EEPROM_ADDR, magic);
  if (magic != UGATE_MAGIC) {
    return;
  }
  float t, tol;
  EEPROM.get(UGATE_EEPROM_ADDR + 4, t);
  EEPROM.get(UGATE_EEPROM_ADDR + 8, tol);
  if (t >= 1.0 && t <= 40.0 && tol >= 0.05 && tol <= 5.0) {
    pickupTargetCm = t;
    pickupToleranceCm = tol;
  }
}

void savePickupGate() {
  EEPROM.put(UGATE_EEPROM_ADDR, UGATE_MAGIC);
  EEPROM.put(UGATE_EEPROM_ADDR + 4, pickupTargetCm);
  EEPROM.put(UGATE_EEPROM_ADDR + 8, pickupToleranceCm);
}

void printPickupGate() {
  Serial.print(F("UGATE,"));
  Serial.print(pickupTargetCm, 2);
  Serial.print(',');
  Serial.println(pickupToleranceCm, 2);
}

void saveUltrasonicCalibration() {
  EEPROM.put(UCAL_EEPROM_ADDR, UCAL_MAGIC);
  EEPROM.put(UCAL_EEPROM_ADDR + 4, calScale);
  EEPROM.put(UCAL_EEPROM_ADDR + 8, calOffset);
}

void loadStraightTrim() {
  unsigned long magic;
  EEPROM.get(STRIM_EEPROM_ADDR, magic);
  if (magic != STRIM_MAGIC) {
    return;
  }
  float t;
  EEPROM.get(STRIM_EEPROM_ADDR + 4, t);
  if (t >= -10.0 && t <= 10.0) {
    strimPct = t;
  }
}

void saveStraightTrim() {
  EEPROM.put(STRIM_EEPROM_ADDR, STRIM_MAGIC);
  EEPROM.put(STRIM_EEPROM_ADDR + 4, strimPct);
}

void printStraightTrim() {
  Serial.print(F("STRIM,"));
  Serial.println(strimPct, 2);
}

float lastSavedBias[4] = {0.0, 0.0, 0.0, 0.0};

void loadSyncBias() {
  unsigned long magic;
  EEPROM.get(SBIAS_EEPROM_ADDR, magic);
  if (magic != SBIAS_MAGIC) {
    return;
  }
  for (byte i = 0; i < 4; i++) {
    float v;
    EEPROM.get(SBIAS_EEPROM_ADDR + 4 + i * 4, v);
    if (v >= -SYNC_BIAS_MAX && v <= SYNC_BIAS_MAX) {
      syncBias[i] = v;
      lastSavedBias[i] = v;
    }
  }
}

// Writes only when a bias has moved enough to matter (limits EEPROM wear).
void saveSyncBias() {
  bool changed = false;
  for (byte i = 0; i < 4; i++) {
    if (fabs(syncBias[i] - lastSavedBias[i]) >= SBIAS_SAVE_DELTA) {
      changed = true;
    }
  }
  if (!changed) {
    return;
  }
  for (byte i = 0; i < 4; i++) {
    EEPROM.put(SBIAS_EEPROM_ADDR + 4 + i * 4, syncBias[i]);
    lastSavedBias[i] = syncBias[i];
  }
  EEPROM.put(SBIAS_EEPROM_ADDR, SBIAS_MAGIC);   // magic last: marks a complete save
}

void printUltrasonicCalibration() {
  Serial.print(F("UCAL,"));
  Serial.print(calScale, 4);
  Serial.print(',');
  Serial.println(calOffset, 3);
}

float getMedianDistanceCm() {
  float a = distSamples[0];
  float b = distSamples[1];
  float c = distSamples[2];

  if ((a <= b && b <= c) || (c <= b && b <= a)) return b;
  if ((b <= a && a <= c) || (c <= a && a <= b)) return a;
  return c;
}

void updateUltrasonic() {
  unsigned long currentTime = millis();
  if (currentTime - lastPingTime < ULTRASONIC_INTERVAL_MS) {
    return;
  }
  lastPingTime = currentTime;

  float raw = readRawUltrasonicCm();
  lastRawCm = raw;
  distSamples[distSampleIdx] = (raw >= 999.0) ? 999.0 : max(0.0, raw * calScale + calOffset);
  distSampleIdx = (distSampleIdx + 1) % 3;

  currentDistanceCm = getMedianDistanceCm();

  // READY_TO_PICKUP only inside [target - tolerance, target + tolerance]
  bool readyNow = (abs(currentDistanceCm - pickupTargetCm) <= pickupToleranceCm);
  bool tooClose = (currentDistanceCm < (pickupTargetCm - pickupToleranceCm));

  // Immediately brake if driving forward when reaching or passing the window
  if ((readyNow || tooClose) && motorsActive && leftDirection > 0 && rightDirection > 0) {
    stopMotors();
  }

  readyToPickup = readyNow;

  // Format: D,<calibrated median cm>,<STATUS>,<raw single reading cm>
  Serial.print(F("D,"));
  Serial.print(currentDistanceCm, 1);
  if (readyToPickup) {
    Serial.print(F(",READY_TO_PICKUP,"));
  }
  else if (tooClose) {
    Serial.print(F(",TOO_CLOSE,"));
  }
  else {
    Serial.print(F(",APPROACHING,"));
  }
  Serial.println(lastRawCm, 2);
}

// =====================================================
// ENCODER RPM CALCULATION AND PI CONTROL
// =====================================================

void updateSpeedControl() {
  if (!motorsActive) {
    return;
  }

  unsigned long currentTime = millis();
  if (currentTime - lastControlTime < CONTROL_INTERVAL_MS) {
    return;
  }

  unsigned long elapsed = currentTime - lastControlTime;
  lastControlTime = currentTime;

  unsigned long leftPulses;
  unsigned long rightPulses;

  noInterrupts();
  leftPulses = leftPulseCount;
  rightPulses = rightPulseCount;
  leftPulseCount = 0;
  rightPulseCount = 0;
  interrupts();

  // Calculate RPM
  float elapsedMinutes = elapsed / 60000.0;
  float measuredLeftRPM = (leftPulses / (float)ENCODER_PULSES_PER_REV) / elapsedMinutes;
  float measuredRightRPM = (rightPulses / (float)ENCODER_PULSES_PER_REV) / elapsedMinutes;

  if (!rpmInitialized) {
    leftRPM = measuredLeftRPM;
    rightRPM = measuredRightRPM;
    rpmInitialized = true;
  }
  else {
    leftRPM = FILTER_ALPHA * measuredLeftRPM + (1.0 - FILTER_ALPHA) * leftRPM;
    rightRPM = FILTER_ALPHA * measuredRightRPM + (1.0 - FILTER_ALPHA) * rightRPM;
  }

  // Scale target RPM proportionally to requested PWM so joystick speed & turns work naturally
  float targetLeftRPM = (baseLeftPWM / 255.0) * MAX_TARGET_RPM;
  float targetRightRPM = (baseRightPWM / 255.0) * MAX_TARGET_RPM;

  // Overall speed only (both wheels together). Keeping the two wheels
  // equal is the sync controller's job (updateWheelSync), which uses
  // pulse totals instead of these noisy per-window speeds.
  float avgError = 0.5 * ((targetLeftRPM - leftRPM) + (targetRightRPM - rightRPM));
  speedIntegral = constrain(speedIntegral + avgError, -200.0, 200.0);
  commonCorr = constrain((KP * avgError) + (KI * speedIntegral), -SPEED_BOOST_MAX, SPEED_BOOST_MAX);

  applyMotorOutputs();

  // Send structured telemetry to Raspberry Pi
  sendSpeedTelemetry(leftRPM, rightRPM);
}

// =====================================================
// WHEEL SYNC (DRIVE STRAIGHT)
// =====================================================

void updateWheelSync() {
  if (!motorsActive || syncMode < 0) {
    return;
  }
  unsigned long now = millis();
  if (now - lastSyncTime < SYNC_INTERVAL_MS) {
    return;
  }
  float dt = (now - lastSyncTime) / 1000.0;
  lastSyncTime = now;

  unsigned long l, r;
  noInterrupts();
  l = leftTotal - segLeftStart;
  r = rightTotal - segRightStart;
  interrupts();

  // Distance error in pulses, scaled to the commanded ratio:
  // > 0 means the left wheel is ahead of where it should be.
  float wL = baseLeftPWM;
  float wR = baseRightPWM;
  // Straight-line trim (forward/reverse only): scale the left count so the
  // left wheel has to travel strimPct % further before counting as level.
  float lScaled = (float)l;
  if (syncMode == 0 || syncMode == 1) {
    lScaled /= (1.0 + strimPct / 100.0);
  }
  float err = (lScaled * wR - (float)r * wL) / max(wL, wR);

  syncBias[syncMode] = constrain(syncBias[syncMode] + SYNC_KI * err * dt, -SYNC_BIAS_MAX, SYNC_BIAS_MAX);
  syncCorr = constrain(SYNC_KP * err + syncBias[syncMode], -SYNC_CORR_MAX, SYNC_CORR_MAX);

  applyMotorOutputs();
}

// =====================================================
// SERVO CONTROL
// =====================================================

void goHome() {
  stopMotors();

  servoAngles[0] = 90;
  servoAngles[1] = 45;
  servoAngles[2] = 0;
  servoAngles[3] = 90;

  for (byte i = 0; i < 4; i++) {
    armServos[i].write(servoAngles[i]);
  }

  Serial.println(F("OK HOME"));
}

void moveServo(int axis, int angle) {
  if (axis < 1 || axis > 4) {
    Serial.println(F("ERR SERVO AXIS"));
    return;
  }

  angle = constrain(angle, servoMin[axis - 1], servoMax[axis - 1]);
  servoAngles[axis - 1] = angle;
  armServos[axis - 1].write(angle);

  Serial.println(F("OK S"));
}

// =====================================================
// SERIAL COMMAND PROCESSING
// =====================================================

void processCommand(String command) {
  command.trim();
  command.toUpperCase();

  if (command.length() == 0) {
    return;
  }

  if (command == "STOP") {
    stopMotors();
    Serial.println(F("OK STOP"));
    return;
  }

  if (command == "HOME") {
    goHome();
    return;
  }

  // MOTOR: M,leftSpeed,rightSpeed
  if (command.startsWith("M,")) {
    int comma = command.indexOf(',', 2);
    if (comma < 0) {
      Serial.println(F("ERR MOTOR FORMAT"));
      return;
    }

    int leftSpeed = command.substring(2, comma).toInt();
    int rightSpeed = command.substring(comma + 1).toInt();

    driveMotors(leftSpeed, rightSpeed);
    Serial.println(F("OK M"));
    return;
  }

  // PICKUP GATE: UGATE? | UGATE,<target cm>,<tolerance cm>
  if (command == "UGATE?") {
    printPickupGate();
    return;
  }
  if (command.startsWith("UGATE,")) {
    int comma = command.indexOf(',', 6);
    if (comma < 0) {
      Serial.println(F("ERR UGATE FORMAT"));
      return;
    }
    float t = command.substring(6, comma).toFloat();
    float tol = command.substring(comma + 1).toFloat();
    if (t < 1.0 || t > 40.0 || tol < 0.05 || tol > 5.0) {
      Serial.println(F("ERR UGATE RANGE"));
      return;
    }
    pickupTargetCm = t;
    pickupToleranceCm = tol;
    savePickupGate();
    printPickupGate();
    return;
  }

  // STRAIGHT-LINE TRIM: STRIM? | STRIM,<percent>  (+ fixes a left drift)
  if (command == "STRIM?") {
    printStraightTrim();
    return;
  }
  if (command.startsWith("STRIM,")) {
    float t = command.substring(6).toFloat();
    if (t < -10.0 || t > 10.0) {
      Serial.println(F("ERR STRIM RANGE"));
      return;
    }
    strimPct = t;
    // The learned imbalance was for the old target: let it relearn
    syncBias[0] = 0.0;
    syncBias[1] = 0.0;
    saveStraightTrim();
    saveSyncBias();
    printStraightTrim();
    return;
  }

  // ULTRASONIC CALIBRATION: UCAL? | UCAL,RESET | UCAL,<scale>,<offset>
  if (command == "UCAL?") {
    printUltrasonicCalibration();
    return;
  }
  if (command == "UCAL,RESET") {
    calScale = 1.0;
    calOffset = 0.0;
    saveUltrasonicCalibration();
    printUltrasonicCalibration();
    return;
  }
  if (command.startsWith("UCAL,")) {
    int comma = command.indexOf(',', 5);
    if (comma < 0) {
      Serial.println(F("ERR UCAL FORMAT"));
      return;
    }
    float sc = command.substring(5, comma).toFloat();
    float of = command.substring(comma + 1).toFloat();
    if (sc < 0.5 || sc > 1.5 || of < -5.0 || of > 5.0) {
      Serial.println(F("ERR UCAL RANGE"));
      return;
    }
    calScale = sc;
    calOffset = of;
    saveUltrasonicCalibration();
    printUltrasonicCalibration();
    return;
  }

  // SERVO: S,axis,angle
  if (command.startsWith("S,")) {
    int comma = command.indexOf(',', 2);
    if (comma < 0) {
      Serial.println(F("ERR SERVO FORMAT"));
      return;
    }

    int axis = command.substring(2, comma).toInt();
    int angle = command.substring(comma + 1).toInt();

    moveServo(axis, angle);
    return;
  }

  Serial.println(F("ERR COMMAND"));
}

// =====================================================
// SETUP
// =====================================================

void setup() {
  Serial.begin(9600);

  // L298N pins
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  pinMode(ENB, OUTPUT);

  // Ultrasonic pins
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  // Encoder pins
  pinMode(LEFT_ENCODER_PIN, INPUT_PULLUP);
  pinMode(RIGHT_ENCODER_PIN, INPUT_PULLUP);

  // Left encoder: D2 external interrupt
  attachInterrupt(digitalPinToInterrupt(LEFT_ENCODER_PIN), leftEncoderISR, FALLING);

  // Right encoder: D9 pin-change interrupt
  noInterrupts();
  previousRightEncoderState = (PINB & _BV(PB1)) ? HIGH : LOW;
  PCICR |= _BV(PCIE0);
  PCMSK0 |= _BV(PCINT1);
  interrupts();

  loadUltrasonicCalibration();
  loadPickupGate();
  loadStraightTrim();
  loadSyncBias();

  // Initialize motors
  stopMotors();

  // Initialize servos
  for (byte i = 0; i < 4; i++) {
    armServos[i].attach(SERVO_PINS[i]);
    armServos[i].write(servoAngles[i]);
  }

  Serial.println(F("MEXERINGHOY READY"));
}

// =====================================================
// MAIN LOOP
// =====================================================

void loop() {
  while (Serial.available() > 0) {
    char incoming = (char)Serial.read();

    if (incoming == '\n') {
      processCommand(inputLine);
      inputLine = "";
    }
    else if (incoming != '\r') {
      if (inputLine.length() < 48) {
        inputLine += incoming;
      }
      else {
        inputLine = "";
      }
    }
  }

  updateUltrasonic();
  updateWheelSync();
  updateSpeedControl();

  // Motor safety timeout
  if (motorsActive && millis() - lastDriveCommandMs > DRIVE_TIMEOUT_MS) {
    stopMotors();
  }
}