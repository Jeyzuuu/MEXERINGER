import serial
import time
import re

PORT = '/dev/ttyUSB0'  # Change to 'COM3' etc. if on Windows
ser = serial.Serial(PORT, 9600, timeout=0.05)
time.sleep(2.5)
ser.reset_input_buffer()

PWM = 125  # Equal PWM activates MEXERINGER's 20Hz cross-wheel straight-line lock

with open('test2_ultrasonic.csv', 'w') as f:
    f.write("Trial,Sensor_Stop_cm,Ruler_Actual_cm,Status\n")
    try:
        for trial in range(1, 11):
            input(f"\n[Trial {trial}/10] Place ball ~15cm dead-center ahead and press ENTER...")
            ser.reset_input_buffer()
            t_start = time.time()
            last_cmd = 0.0
            stopped_cm, status = "N/A", "TIMEOUT"

            while time.time() - t_start < 10.0:
                now = time.time()
                # Send every 150ms to stay well inside Arduino's 450ms DRIVE_TIMEOUT_MS
                if now - last_cmd >= 0.15:
                    ser.write(f"M,{PWM},{PWM}\n".encode())
                    last_cmd = now

                raw = ser.readline().decode('utf-8', errors='ignore').strip()
                if not raw:
                    continue

                print(f"  [LIVE] {raw}")

                if raw.startswith("D,"):
                    d_match = re.search(r'D,(-?\d+(?:\.\d+)?),([A-Z_]+)', raw)
                    if d_match:
                        dist = float(d_match.group(1))
                        state = d_match.group(2)
                        if state in ("READY_TO_PICKUP", "TOO_CLOSE"):
                            stopped_cm, status = f"{dist:.1f}", state
                            break

            ser.write(b"STOP\n")
            print(f"\n>>> Trial {trial} STOPPED at: {stopped_cm} cm ({status})")
            ruler_cm = input("Measure physical gap with ruler (cm) [or press ENTER to skip]: ").strip()
            if not ruler_cm:
                ruler_cm = stopped_cm
            f.write(f"T{trial},{stopped_cm},{ruler_cm},{status}\n")

    except KeyboardInterrupt:
        ser.write(b"STOP\n")
        print("\nEmergency STOP sent.")

ser.close()
print("\nDone! Saved -> test2_ultrasonic.csv")