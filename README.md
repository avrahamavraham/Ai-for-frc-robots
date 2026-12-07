# FRC Swerve RL & Sim-to-Real Autonomous Navigation System

A complete, production-ready Reinforcement Learning & Sim-to-Real autonomous navigation and task-execution pipeline for an **FRC CTRE Phoenix 6 Swerve Drive** robot using **Dual Limelight MegaTag2** pose estimation and **NetworkTables 4 (`pyntcore`)**.

## Architecture & Robot Specifications

- **Robot Physical Build (`robot_config.yaml`)**:
  - Dimensions: **18.55 in** (`0.4712 m`, front-to-back X) x **24.55 in** (`0.6236 m`, left-to-right width Y)
  - **Front (`+X`, wider 24.55" side)**: Intake mechanism (`Open Intake`, `Close Intake`)
  - **Rear (`-X`, wider 24.55" side)**: Shooter mechanism (`Shoot`, `Pass`)
  - Limits: `4.6 m/s` linear velocity, `6.5 m/s^2` accel, `8.5 rad/s` angular velocity, `14.0 rad/s^2` angular accel, `50 Hz` (`0.02 s`) loop.
- **Coordinate System**: Always WPILib **Blue-Alliance Origin** (`(0,0)` at Blue right corner, `+X` toward Red, `+Y` left, `0 rad` facing Red). `FRCAIBridge.java` uses `ForwardPerspectiveValue.BlueAlliance` and flips Red targets automatically via `DriverStation.getAlliance()`.
- **Task Modes (`task_mode`)**:
  - `0` — `DriveToPose`: Smooth field-centric pose navigation and full settle.
  - `1` — `IntakePiece`: Approach game piece front-first (`+X`), command `Open Intake`, pick up piece, then command `Close Intake`.
  - `2` — `ScorePiece`: Drive to scoring pose with rear shooter (`-X`) aimed at target, settle velocity, and trigger `Shoot`.
  - `3` — `PassPiece`: Drive to pass pose with rear shooter (`-X`) aimed toward pass zone and trigger `Pass`.
- **Sim-to-Real Observation & Action Interface**:
  - **22-float normalized observation vector** (robot-frame goal vector, fine proximity, heading `sin/cos`, velocities, global normalized pose/heading, `has_piece`, `intake_open`, 2-bit `task_mode`, and 2 closest obstacle threats merging static YAML obstacles + dynamic opponents).
  - **5D continuous policy output**: `[vx, vy, omega, intake_cmd, shooter_cmd]` decoded into field-relative `(XMetersPerSec, YMetersPerSec, OmegaRadiansPerSec)` plus `OPEN_INTAKE`, `CLOSE_INTAKE`, `SHOOT`, and `PASS`.

## Project Files

| File | Purpose |
| :--- | :--- |
| [robot_config.yaml](robot_config.yaml) | Master field, obstacle, AprilTag, robot geometry, DR, NT4, and PPO hyperparameters |
| [requirements.txt](requirements.txt) | Python dependencies for training, ONNX Runtime, NT4, and visualization |
| [setup_ubuntu.sh](setup_ubuntu.sh) | Automated ARM64 setup for Oracle Cloud `VM.Standard.A1.Flex` |
| [frc_sim.py](frc_sim.py) | Pure-NumPy Gymnasium environment (`FRCSwerveSimEnv`) with OBB collisions, Limelight model & defense bots |
| [visualize_sim.py](visualize_sim.py) | Real-time 2D field visualizer (Pygame primary + Matplotlib fallback) |
| [train_ai.py](train_ai.py) | Multi-core `SubprocVecEnv` PPO trainer with `VecNormalize`, checkpoints & verified ONNX export |
| [nt4_bridge.py](nt4_bridge.py) | Zero-PyTorch 50 Hz `onnxruntime` + `pyntcore` NT4 bridge with 100 ms watchdog failsafe |
| [FRCAIBridge.java](FRCAIBridge.java) | Drop-in WPILib Java Subsystem & Commands for CTRE Phoenix 6 Swerve |

---

## 1. Training on Oracle Cloud Ubuntu Server (ARM64)

Target VM: Oracle Cloud Always Free `VM.Standard.A1.Flex` (`aarch64`, 4 OCPU, 24 GB RAM, Ubuntu 22.04/24.04).

### Initial Setup
```bash
git clone https://github.com/avrahamavraham/Ai-for-frc-robots.git AIREALFRCBOT
cd AIREALFRCBOT
chmod +x setup_ubuntu.sh
./setup_ubuntu.sh
source venv/bin/activate
```

### Benchmark the Physics Simulator
```bash
python3 frc_sim.py
```

### Launch Background Training in `tmux`
Pin OpenMP/MKL threads to `1` per worker so all 4 ARM64 OCPUs run parallel `SubprocVecEnv` workers without thread contention:
```bash
tmux new -s frc_ai
source venv/bin/activate
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 train_ai.py --n-envs 4 --timesteps 2000000
```
Detach safely with `Ctrl+B` then `D`. Reattach anytime:
```bash
tmux attach -t frc_ai
```

### Monitor, Resume, and Export
- **TensorBoard** (forward port `6006` via SSH if desired):
  ```bash
  tensorboard --logdir logs/ --bind_all
  ```
- **Resume an interrupted run**:
  ```bash
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 train_ai.py \
    --resume checkpoints/frc_ppo_500000_steps.zip --timesteps 2000000
  ```
- **Re-export `.zip` checkpoint to `frc_policy.onnx`**:
  ```bash
  python3 train_ai.py --export-only checkpoints/best_model/best_model.zip --output frc_policy.onnx
  ```
- Copy `frc_policy.onnx` (normalization is baked directly inside the ONNX graph) to your laptop or coprocessor:
  ```bash
  scp ubuntu@<oracle-vm-ip>:~/AIREALFRCBOT/frc_policy.onnx .
  ```

---

## 2. Visual Verification on Your Laptop

Verify the trained policy (or preview the simulation with `--demo` before training):
```bash
# With trained ONNX policy
python3 visualize_sim.py --model frc_policy.onnx

# With SB3 checkpoint directly (auto-loads vecnormalize.pkl if present)
python3 visualize_sim.py --model checkpoints/best_model/best_model.zip

# Preview physics & dual-Limelight cones before training
python3 visualize_sim.py --demo
```
**Pygame Interactive Controls**:
- **Left-Click**: Move `(goal_x, goal_y)` live anywhere on the field
- **Right-Click / `Q` / `E` / Mouse Wheel**: Rotate `goal_heading`
- **`0` / `1` / `2` / `3`**: Switch live between `DriveToPose`, `IntakePiece`, `ScorePiece`, `PassPiece`
- **`D`**: Cycle active defense robots (`0 -> 1 -> 2`)
- **`R` / `Space`**: Reset episode / Pause

---

## 3. Testing Against WPILib Java Robot Simulator

Test the full NetworkTables 4 loop with your real Phoenix 6 Java robot code **before touching physical hardware**.

### Step A — Install `FRCAIBridge.java` in Your Robot Project
1. Copy `FRCAIBridge.java` into `src/main/java/frc/robot/subsystems/FRCAIBridge.java`.
2. Wire your `CommandSwerveDrivetrain`, mechanism callbacks, and driver joystick override inside `RobotContainer.java`:

```java
// In RobotContainer.java:
private final CommandSwerveDrivetrain drivetrain = TunerConstants.createDrivetrain();

private final FRCAIBridge aiBridge = new FRCAIBridge(
    drivetrain,
    new FRCAIBridge.MechanismController() {
        @Override public void openIntake()  { intake.openAndRun(); }
        @Override public void closeIntake() { intake.stowAndStop(); }
        @Override public void shoot()       { shooter.fireShot(); }
        @Override public void passPiece()   { shooter.passShot(); }
        @Override public boolean hasGamePiece() { return intake.hasPiece(); }
        @Override public boolean isIntakeOpen() { return intake.isOpen(); }
    }
);

private boolean driverMovedSticks() {
    return Math.hypot(joystick.getLeftX(), joystick.getLeftY()) > 0.12
        || Math.abs(joystick.getRightX()) > 0.12;
}

private void configureBindings() {
    // Teleop driver-assist button: intake piece at field coordinate (auto-cancels on stick move)
    joystick.a().whileTrue(
        aiBridge.intakePieceCommand(
            new Pose2d(2.90, 4.10, Rotation2d.kZero),
            true,
            this::driverMovedSticks
        )
    );

    // Teleop driver-assist button: score using rear (-X) shooter aimed at Blue speaker/hub
    joystick.b().whileTrue(
        aiBridge.scoreAtTargetCommand(
            new Translation2d(2.15, 5.55),  // Desired robot shooting spot (Blue origin)
            new Translation2d(0.0, 5.55),   // Target point to aim rear (-X) shooter at
            true,
            this::driverMovedSticks
        )
    );
}
```

3. Feed **Limelight MegaTag2** into `drivetrain.addVisionMeasurement(...)` inside your vision subsystem (see reference block at the bottom of `FRCAIBridge.java`).

### Step B — Run Desktop Sim + `nt4_bridge.py`
1. In VS Code WPILib, run **WPILib: Simulate Robot Code** (`./gradlew simulateJava`).
2. On the same machine, run:
   ```bash
   python3 nt4_bridge.py --sim --model frc_policy.onnx
   ```
3. Enable Teleop or Autonomous in the Sim GUI and hold your AI trigger button. Verify `/SmartDashboard/AI/Output/` updates at 50 Hz, `heartbeat` increments, `inference_ms` is `< 1 ms`, and touching the joystick cancels AI control immediately.

---

## 4. Live Robot Deployment (Driver Station or Onboard Coprocessor)

1. Set your real FRC team number in [robot_config.yaml](robot_config.yaml):
   ```yaml
   team:
     team_number: 1234  # Resolves 10.12.34.2 / mDNS / USB automatically
   ```
2. **Recommended first physical test**: start with a safe speed cap:
   ```bash
   python3 nt4_bridge.py --model frc_policy.onnx --speed-scale 0.40
   ```
3. For full-speed operation once verified:
   ```bash
   python3 nt4_bridge.py --model frc_policy.onnx
   ```
   *(On a Driver Station laptop or Linux coprocessor such as an Orange Pi / Raspberry Pi connected over Ethernet, `nt4_bridge.py` requires only `onnxruntime`, `pyntcore`, `numpy`, and `pyyaml` — zero PyTorch needed.)*

### Safety Failsafes Checklist
- **NT4 Disconnect / Stale Telemetry (`> 100 ms`)**: `nt4_bridge.py` immediately outputs `(0, 0, 0)` velocities and `trigger_mechanism = false`.
- **Python Heartbeat Watchdog (`> 100 ms`)**: `FRCAIBridge.java` monitors `/SmartDashboard/AI/Output/heartbeat` every 20 ms and commands `SwerveDriveBrake` if the bridge stalls.
- **Velocity Clamping**: Both `nt4_bridge.py` and `FRCAIBridge.java` clamp outputs to `4.6 m/s` and `8.5 rad/s`.
- **Instant Driver Override**: Any joystick movement above deadband immediately interrupts the active AI command and returns control to the human driver.
