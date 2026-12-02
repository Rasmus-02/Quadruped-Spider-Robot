from pathlib import Path
import select
import sys
import time
import numpy as np
import onnxruntime as ort
from MotorControll.motor_controller import MotorController

# Constants matching SinglelegEnvCfg
POLICY_DIR = Path(__file__).resolve().parent / "TrainedPolicies"
POLICY_NAME = "single_leg.onnx"
POLICY_PATH = str(POLICY_DIR / POLICY_NAME)

CONTROL_DT = 0.02  # 50 Hz
DEFAULT_POS = np.array([0.7854, 0.3491, -0.3491], dtype=np.float32)
ACTION_SCALE = 0.25
VEL_SCALE = 0.05

# Homing parameters
INITIALIZATION_SPEED = 0.25          # rad/s max slew rate in Python
INITIALIZATION_TOLERANCE = 0.05     # rad (~2.8 deg) arrival tolerance

# Physical joint safety limits (rad) [Hip, Femur, Tibia]
JOINT_MIN = np.array([0.35, -0.785, -0.87], dtype=np.float32)
JOINT_MAX = np.array([1.22,  0.785,  0.87], dtype=np.float32)

# Sign multipliers (+1.0 or -1.0) if any real motor axis is inverted from USD
AXIS_SIGN = np.array([1.0, 1.0, 1.0], dtype=np.float32)


def enter_pressed() -> bool:
    """Non-blocking check for Enter key on stdin."""
    readable, _, _ = select.select([sys.stdin], [], [], 0.0)
    if readable:
        sys.stdin.readline()
        return True
    return False


def main():
    session = ort.InferenceSession(POLICY_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    mc = MotorController(port="/dev/ttyACM0", baudrate=1000000)
    last_action = np.zeros(3, dtype=np.float32)
    cmd_12 = np.zeros(12, dtype=np.float32)

    try:
        # Wait for healthy CAN feedback
        print("Waiting for healthy motor telemetry...")
        while True:
            pos, vel, tau, healthy = mc.get_observation()
            if healthy:
                break
            time.sleep(0.01)

        # =========================== SOFT INITIALIZATION ================================
        # Ramp from current measured angles to DEFAULT_POS and wait until settled
        print("Initializing leg to default upright pose...")
        current_cmd = pos[:3] * AXIS_SIGN
        max_step = INITIALIZATION_SPEED * CONTROL_DT

        while True:
            loop_start = time.perf_counter()
            pos, vel, tau, healthy = mc.get_observation()
            if not healthy:
                print("WARNING: Motor telemetry unhealthy during initialization.")
                time.sleep(CONTROL_DT)
                continue

            joint_pos = pos[:3] * AXIS_SIGN

            # Step command smoothly toward DEFAULT_POS
            diff = DEFAULT_POS - current_cmd
            current_cmd = current_cmd + np.clip(diff, -max_step, max_step)

            cmd_12[:3] = current_cmd * AXIS_SIGN
            mc.send_action(cmd_12)

            # Check if ramp finished AND physical motors reached target
            cmd_done = np.all(np.abs(DEFAULT_POS - current_cmd) < 1e-4)
            pos_error = np.max(np.abs(DEFAULT_POS - joint_pos))
            if cmd_done and pos_error < INITIALIZATION_TOLERANCE:
                break

            elapsed = time.perf_counter() - loop_start
            if CONTROL_DT - elapsed > 0:
                time.sleep(CONTROL_DT - elapsed)

        # ============================= MAIN POLICY LOOP =================================
        # Hold upright pose at 50 Hz until user presses Enter to Arm the RL policy
        print("Initialization complete. Holding upright pose. Press Enter to start RL policy...")
        cmd_12[:3] = DEFAULT_POS * AXIS_SIGN
        while not enter_pressed():
            loop_start = time.perf_counter()
            mc.get_observation()
            mc.send_action(cmd_12)

            elapsed = time.perf_counter() - loop_start
            if CONTROL_DT - elapsed > 0:
                time.sleep(CONTROL_DT - elapsed)

        # Run 50 Hz RL policy loop
        print("RL Policy Active. Ctrl+C to stop.")
        while True:
            loop_start = time.perf_counter()

            pos, vel, tau, healthy = mc.get_observation()
            if not healthy:
                print("WARNING: Motor telemetry unhealthy, holding last command.")
                time.sleep(CONTROL_DT)
                continue

            # Map hardware angles into Isaac Lab joint frame
            joint_pos = pos[:3] * AXIS_SIGN
            joint_vel = vel[:3] * AXIS_SIGN

            # Build 9D observation vector: [joint_pos_rel, joint_vel_scaled, last_action]
            obs = np.concatenate([
                joint_pos - DEFAULT_POS,
                joint_vel * VEL_SCALE,
                last_action,
            ]).astype(np.float32)

            # Run policy forward pass (batch size 1, 9 obs -> 3 joint actions)
            outputs = session.run(None, {input_name: obs[None, :]})
            raw_action = np.asarray(outputs[0], dtype=np.float32)[0]
            action = np.clip(raw_action, -1.0, 1.0)
            last_action = action.copy()

            # Compute target angles and clamp to mechanical limits
            target_pos = np.clip(DEFAULT_POS + ACTION_SCALE * action, JOINT_MIN, JOINT_MAX)

            # Map back to hardware motor coordinates and transmit
            cmd_12[:3] = target_pos * AXIS_SIGN
            mc.send_action(cmd_12)

            # Maintain steady 50 Hz cadence
            elapsed = time.perf_counter() - loop_start
            sleep_time = CONTROL_DT - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopping policy, holding current position...")
    finally:
        mc.close()


if __name__ == "__main__":
    main()