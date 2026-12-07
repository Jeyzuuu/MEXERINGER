import serial, time

PORT = '/dev/ttyUSB0' # Change to 'COM3' etc. if on Windows
ser = serial.Serial(PORT, 9600, timeout=0.1)
time.sleep(2.5) # Wait for Arduino bootloader reset
ser.reset_input_buffer()

# 1. AUTOMATIC PI SPEED STEP-RESPONSE TEST (3 SECONDS)
print("\n--- TEST 1: PI SPEED STEP RESPONSE (3s) ---")
print("Ensure 7.4V Motor Switch is ON and front sensor has >10cm clearance. Starting in 2s...")
time.sleep(2)

with open('test1_pi_speed.csv', 'w') as f:
    f.write("Time_s,Left_RPM,Right_RPM,Avg_RPM,Speed_mps\n")
    t0 = time.time()
    last_cmd = 0.0
    while time.time() - t0 < 3.2:
        now = time.time()
        # Keep refreshing M,255,255 every 150ms so DRIVE_TIMEOUT_MS (450ms) never trips
        if now - last_cmd >= 0.15:
            ser.write(b"M,255,255\n")
            last_cmd = now
        line = ser.readline().decode('utf-8', errors='ignore').strip()
        if line.startswith("SPD,"):
            t = round(now - t0, 2)
            vals = line.split(",")[1:]
            f.write(f"{t},{','.join(vals)}\n")
            print(f"t={t}s | L:{vals[0]} RPM | R:{vals[1]} RPM")
        elif line.startswith("D,") and ("READY_TO_PICKUP" in line or "TOO_CLOSE" in line):
            print(f"[BLOCKED BY SENSOR]: {line}")
    ser.write(b"STOP\n")
print("Saved -> test1_pi_speed.csv")

# 2. INTERACTIVE HC-SR04 10-TRIAL PROXIMITY STOP TEST
print("\n--- TEST 2: HC-SR04 PROXIMITY STOP (10 TRIALS) ---")
with open('test2_ultrasonic.csv', 'w') as f:
    f.write("Trial,Logged_Stop_cm,Status\n")
    for trial in range(1, 11):
        input(f"\nPlace ball ~20cm in front of sensor and press ENTER for Trial {trial}/10...")
        ser.reset_input_buffer()
        t_start = time.time()
        last_cmd = 0.0
        stopped_cm, status = "N/A", "TIMEOUT"
        while time.time() - t_start < 5.0:
            now = time.time()
            if now - last_cmd >= 0.15:
                ser.write(b"M,140,140\n")
                last_cmd = now
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line.startswith("D,"):
                parts = line.split(",")
                if len(parts) >= 3 and parts[2] in ("READY_TO_PICKUP", "TOO_CLOSE"):
                    stopped_cm, status = parts[1], parts[2]
                    break
        ser.write(b"STOP\n")
        print(f"Trial {trial}: Stopped at {stopped_cm} cm ({status})")
        f.write(f"T{trial},{stopped_cm},{status}\n")

ser.close()
print("\nAll done! Check test1_pi_speed.csv and test2_ultrasonic.csv.")