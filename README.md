# MEXERINGHOY Hand Controller

A touch-first, landscape-oriented controller for a phone or tablet. It is designed around where the hands go:

- **Manual:** left thumb drives; right thumb jogs base rotation, shoulder, elbow, and gripper.
- **Semi-Automatic:** arm jog controls are hidden; the operator drives the robot and supervises the intended assisted pickup/sorting sequence.
- **Automatic:** drive joystick and arm jog controls are hidden; the robot is intended to take over navigation and all four arm axes. STOP remains available.
- **Center:** live camera view, control-mode selector, and the four-ball sorting order.

This replaces the vertically stacked dashboard layout. It is not just a visual mock-up: the drive joystick sends motor commands while held, the four axis controls send servo-angle commands while held, Home sends a four-axis home command, and STOP sends a drive stop command.

## Install / run on Windows

1. Extract this folder.
2. Double-click `start_windows.bat`.
3. Open `http://127.0.0.1:5000` in Chrome or Edge.
4. Rotate the phone/tablet to **landscape**.
5. Select the Arduino COM port and connect.
6. Start the camera if needed.

The included `start_windows.bat` uses `python`, creates `.venv`, installs `requirements.txt`, and starts Flask.

## Command protocol

- `M,left,right`: differential-drive values from -255 to 255.
- `S,axis,angle`: axis 1=base, 2=shoulder, 3=elbow, 4=gripper; angle 0..180.
- `STOP`: stop drive motors.
- `HOME`: stop drive motors and send the servos to the firmware rest pose (base 90, shoulder 45, elbow 0, gripper 90). Auto mode uses the saved HOME pose from poses.json instead.

The Arduino firmware includes a 450 ms motor-command watchdog. If the browser stops sending drive updates, the firmware stops the motors. Browser STOP is still a software command, not a physical emergency-stop circuit.

## Proposed wiring map — verify against your final schematic

| Function | Arduino Uno pin |
|---|---:|
| Servo 1 — base rotation | D3 |
| TB6612 STBY | D4 |
| TB6612 PWMA | D5 |
| TB6612 PWMB | D6 |
| TB6612 AIN1 | D7 |
| TB6612 AIN2 | D8 |
| TB6612 BIN1 | D9 |
| TB6612 BIN2 | D10 |
| Servo 2 — shoulder | D11 |
| Servo 3 — elbow/arm | D12 |
| Servo 4 — gripper | D13 |

This is the pin allocation discussed for the project, not a verification of your latest schematic. Confirm motor direction and each servo signal wire before applying power. If any pin differs in your schematic, edit the constants in `mexeringhoy_controller.ino` to match it.

## First test procedure

1. Lift the wheels off the floor and remove any object from the gripper.
2. Keep motor power disabled while checking each servo direction and mechanical limit.
3. Set safe angle limits for the actual arm before using it. The UI currently allows 0–180 degrees as a generic range; that is not a guarantee your mechanism can safely move through that range.
4. Check forward/reverse and left/right motor orientation with the wheels raised. Swap a motor's leads or invert its sign in firmware if direction is wrong.
5. Test the drive joystick at low speed first.

## Power and safety

- Do not power four servos from the Arduino 5V pin or the USB port. Use a suitable regulated servo supply with enough current for the stall load, and connect its ground to Arduino GND.
- The TB6612 motor supply and logic supply must follow the driver board's ratings and the actual power-bank/regulated-rail design. Do not connect power sources together indiscriminately.
- Browser STOP is not a hardware emergency stop. Use a physical power cutoff for testing.

## Mode and automation status

Manual drive and four-axis jog controls send live serial commands. The Manual / Semi / Auto selector changes the available controls: Manual shows the four arm jog controls; Semi hides manual arm jog controls but leaves manual driving available; Auto hides both manual drive and arm controls. The two preset sorting arrangements plus Custom plan enforce exactly two orange and two white balls. The sorting plan is stored by the local app. Selecting Semi or Auto changes the interface and stops any active manual drive command. Semi runs the arm pick/place macros on request. Auto (started with its Start button) runs the full sort: camera ArUco/zone/ball detection, driving to the pickup zone, ultrasonic-assisted ball lock-on, grasp with up to 3 retries, carrying to the matching drop-off slot, placing, and a final camera check that the drop-off zone holds the planned balls (reported as verified or NOT verified).

### Pickup range: close / long

There are two ways of gripping the ball. The robot picks one from the ultrasonic reading; there is no switch:

- **CLOSE RANGE** (formerly "ground"): ball in the close window, default **4.0 ± 0.4 cm**.
- **LONG RANGE** (formerly "rack"): ball in the long window, the distance the Arduino had before (6.3 ± 0.2 cm).
- Anywhere else: not ready, no grab.

Each range has its own hover / grasp-open arm poses (edit them with the **EDIT POSES FOR** buttons in the arm calibrator), its own READY window and its own camera grip point.

- **Semi:** drive in until the ball is in either window and press Pick Up. The robot brakes by itself at the close window; for long range, stop at the long distance yourself. Between the windows, Pick Up is refused.
- **Auto:** drives in for a close-range grab. If it can't get any closer and the ball is in the long window, it grabs from there with the long-range poses.

Set both windows in the ultrasonic calibration window (tap the cm reading). Keep them apart. The Arduino stores only one window, so the app always gives it the nearer one (on connect and when you save). **CALIBRATE GRIP POINT** saves the grip point for the range the ball is in. Do it at least once with the ball at the close distance; until then the close-range grip point is estimated from the long-range one. Windows and grip points are stored in `pickup_ranges.json`.

The camera preview is live only; color recognition and object tracking are not yet connected.
