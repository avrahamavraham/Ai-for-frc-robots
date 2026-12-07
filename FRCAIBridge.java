package frc.robot.subsystems;

import com.ctre.phoenix6.swerve.SwerveDrivetrain.SwerveDriveState;
import com.ctre.phoenix6.swerve.SwerveModule.DriveRequestType;
import com.ctre.phoenix6.swerve.SwerveRequest;
import edu.wpi.first.math.MathUtil;
import edu.wpi.first.math.geometry.Pose2d;
import edu.wpi.first.math.geometry.Rotation2d;
import edu.wpi.first.math.geometry.Translation2d;
import edu.wpi.first.math.kinematics.ChassisSpeeds;
import edu.wpi.first.networktables.BooleanPublisher;
import edu.wpi.first.networktables.BooleanSubscriber;
import edu.wpi.first.networktables.DoublePublisher;
import edu.wpi.first.networktables.DoubleSubscriber;
import edu.wpi.first.networktables.IntegerPublisher;
import edu.wpi.first.networktables.IntegerSubscriber;
import edu.wpi.first.networktables.NetworkTable;
import edu.wpi.first.networktables.NetworkTableInstance;
import edu.wpi.first.wpilibj.DriverStation;
import edu.wpi.first.wpilibj.DriverStation.Alliance;
import edu.wpi.first.wpilibj.Timer;
import edu.wpi.first.wpilibj2.command.Command;
import edu.wpi.first.wpilibj2.command.Commands;
import edu.wpi.first.wpilibj2.command.SubsystemBase;
import java.util.function.BooleanSupplier;

/**
 * Drop-in WPILib Command-Based Subsystem bridging a CTRE Phoenix 6 Swerve drivetrain
 * and robot mechanisms (Front Intake, Rear Shooter) to the Python RL ONNX policy
 * over NetworkTables 4 (/SmartDashboard/AI/).
 *
 * <p>Physical Robot & Field Conventions:
 * <ul>
 *   <li>Origin: Always WPILib Blue-Alliance corner (0,0), +X toward Red, +Y left.</li>
 *   <li>Robot Front (+X, 24.55 in wide): Intake side.</li>
 *   <li>Robot Rear (-X, 24.55 in wide): Shooter / Pass side.</li>
 *   <li>Safety: 100 ms heartbeat watchdog, speed clamping, and instant driver joystick override.</li>
 * </ul>
 */
public class FRCAIBridge extends SubsystemBase {
    // Field & Speed Safety Limits (match robot_config.yaml — 2026 REBUILT 16.54m x 8.07m)
    public static final double FIELD_LENGTH_METERS = 16.54;
    public static final double FIELD_WIDTH_METERS = 8.07;
    public static final double MAX_LINEAR_VEL_MPS = 4.6;
    public static final double MAX_ANGULAR_VEL_RADPS = 8.5;
    public static final double HEARTBEAT_TIMEOUT_SECONDS = 0.100; // 100 ms watchdog
    public static final double NO_OBSTACLE_SENTINEL = -999.0;

    // Task Modes sent to Python ONNX Bridge
    public static final int MODE_DRIVE_TO_POSE = 0;
    public static final int MODE_INTAKE_PIECE = 1;
    public static final int MODE_SCORE_PIECE = 2;
    public static final int MODE_PASS_PIECE = 3;

    // Mechanism Actions received from Python ONNX Bridge
    public static final int MECH_IDLE = 0;
    public static final int MECH_OPEN_INTAKE = 1;
    public static final int MECH_CLOSE_INTAKE = 2;
    public static final int MECH_SHOOT = 3;
    public static final int MECH_PASS = 4;

    /** Callback interface for robot mechanisms controlled by the AI policy. */
    public interface MechanismController {
        void openIntake();
        void closeIntake();
        void shoot();
        void passPiece();
        boolean hasGamePiece();
        boolean isIntakeOpen();
    }

    private final CommandSwerveDrivetrain m_drivetrain;
    private final MechanismController m_mechanisms;

    // Phoenix 6 FieldCentric request explicitly locked to BlueAlliance perspective
    // so AI outputs (always Blue-origin) work identically on both Blue & Red alliances.
    private final SwerveRequest.FieldCentric m_aiDriveRequest =
        new SwerveRequest.FieldCentric()
            .withForwardPerspective(SwerveRequest.ForwardPerspectiveValue.BlueAlliance)
            .withDriveRequestType(DriveRequestType.Velocity);

    private final SwerveRequest.SwerveDriveBrake m_brakeRequest = new SwerveRequest.SwerveDriveBrake();

    // NT4 Publishers: Telemetry -> Python
    private final DoublePublisher m_pubRobotX;
    private final DoublePublisher m_pubRobotY;
    private final DoublePublisher m_pubRobotHeading;
    private final DoublePublisher m_pubVx;
    private final DoublePublisher m_pubVy;
    private final DoublePublisher m_pubOmega;
    private final BooleanPublisher m_pubHasPiece;
    private final BooleanPublisher m_pubIntakeOpen;
    private final IntegerPublisher m_pubTelemHeartbeat;
    private final DoublePublisher m_pubObs1X;
    private final DoublePublisher m_pubObs1Y;
    private final DoublePublisher m_pubObs1Vx;
    private final DoublePublisher m_pubObs1Vy;
    private final DoublePublisher m_pubObs2X;
    private final DoublePublisher m_pubObs2Y;
    private final DoublePublisher m_pubObs2Vx;
    private final DoublePublisher m_pubObs2Vy;

    // NT4 Publishers: Command -> Python
    private final BooleanPublisher m_pubEnabled;
    private final DoublePublisher m_pubGoalX;
    private final DoublePublisher m_pubGoalY;
    private final DoublePublisher m_pubGoalHeading;
    private final IntegerPublisher m_pubTaskMode;

    // NT4 Subscribers: Output <- Python
    private final DoubleSubscriber m_subTargetVx;
    private final DoubleSubscriber m_subTargetVy;
    private final DoubleSubscriber m_subTargetOmega;
    private final BooleanSubscriber m_subTriggerMech;
    private final IntegerSubscriber m_subMechAction;
    private final BooleanSubscriber m_subOpenIntake;
    private final BooleanSubscriber m_subCloseIntake;
    private final BooleanSubscriber m_subShoot;
    private final BooleanSubscriber m_subPass;
    private final IntegerSubscriber m_subHeartbeat;
    private final DoubleSubscriber m_subInferenceMs;

    // Watchdog & Command State
    private long m_telemCounter = 0;
    private long m_lastRxHeartbeat = -1;
    private double m_lastHeartbeatTimeSec = 0.0;
    private boolean m_aiEnabled = false;
    private Pose2d m_activeGoal = new Pose2d();
    private int m_activeTaskMode = MODE_DRIVE_TO_POSE;

    public FRCAIBridge(CommandSwerveDrivetrain drivetrain, MechanismController mechanisms) {
        this.m_drivetrain = drivetrain;
        this.m_mechanisms = mechanisms;

        NetworkTableInstance nt = NetworkTableInstance.getDefault();
        NetworkTable telemTable = nt.getTable("SmartDashboard/AI/Telemetry");
        NetworkTable cmdTable = nt.getTable("SmartDashboard/AI/Command");
        NetworkTable outTable = nt.getTable("SmartDashboard/AI/Output");

        // Telemetry Publishers
        m_pubRobotX = telemTable.getDoubleTopic("robot_x").publish();
        m_pubRobotY = telemTable.getDoubleTopic("robot_y").publish();
        m_pubRobotHeading = telemTable.getDoubleTopic("robot_heading_rad").publish();
        m_pubVx = telemTable.getDoubleTopic("vx").publish();
        m_pubVy = telemTable.getDoubleTopic("vy").publish();
        m_pubOmega = telemTable.getDoubleTopic("omega").publish();
        m_pubHasPiece = telemTable.getBooleanTopic("has_piece").publish();
        m_pubIntakeOpen = telemTable.getBooleanTopic("intake_open").publish();
        m_pubTelemHeartbeat = telemTable.getIntegerTopic("telemetry_heartbeat").publish();

        // Placeholder opponent publishers (sentinel -999.0 when no opponent tracker exists)
        m_pubObs1X = telemTable.getDoubleTopic("obs1_x").publish();
        m_pubObs1Y = telemTable.getDoubleTopic("obs1_y").publish();
        m_pubObs1Vx = telemTable.getDoubleTopic("obs1_vx").publish();
        m_pubObs1Vy = telemTable.getDoubleTopic("obs1_vy").publish();
        m_pubObs2X = telemTable.getDoubleTopic("obs2_x").publish();
        m_pubObs2Y = telemTable.getDoubleTopic("obs2_y").publish();
        m_pubObs2Vx = telemTable.getDoubleTopic("obs2_vx").publish();
        m_pubObs2Vy = telemTable.getDoubleTopic("obs2_vy").publish();

        // Command Publishers
        m_pubEnabled = cmdTable.getBooleanTopic("enabled").publish();
        m_pubGoalX = cmdTable.getDoubleTopic("goal_x").publish();
        m_pubGoalY = cmdTable.getDoubleTopic("goal_y").publish();
        m_pubGoalHeading = cmdTable.getDoubleTopic("goal_heading_rad").publish();
        m_pubTaskMode = cmdTable.getIntegerTopic("task_mode").publish();

        // Output Subscribers
        m_subTargetVx = outTable.getDoubleTopic("target_vx").subscribe(0.0);
        m_subTargetVy = outTable.getDoubleTopic("target_vy").subscribe(0.0);
        m_subTargetOmega = outTable.getDoubleTopic("target_omega").subscribe(0.0);
        m_subTriggerMech = outTable.getBooleanTopic("trigger_mechanism").subscribe(false);
        m_subMechAction = outTable.getIntegerTopic("mechanism_action").subscribe(MECH_IDLE);
        m_subOpenIntake = outTable.getBooleanTopic("open_intake").subscribe(false);
        m_subCloseIntake = outTable.getBooleanTopic("close_intake").subscribe(false);
        m_subShoot = outTable.getBooleanTopic("shoot").subscribe(false);
        m_subPass = outTable.getBooleanTopic("pass_piece").subscribe(false);
        m_subHeartbeat = outTable.getIntegerTopic("heartbeat").subscribe(-1);
        m_subInferenceMs = outTable.getDoubleTopic("inference_ms").subscribe(0.0);

        // Initialize placeholder obstacle topics once
        setOpponentObstacles(NO_OBSTACLE_SENTINEL, NO_OBSTACLE_SENTINEL, 0, 0, NO_OBSTACLE_SENTINEL, NO_OBSTACLE_SENTINEL, 0, 0);
    }

    @Override
    public void periodic() {
        double now = Timer.getFPGATimestamp();
        m_telemCounter++;

        // 1. Read Phoenix 6 SwerveDriveState (Pose is field-relative Blue-origin; Speeds are robot-relative!)
        SwerveDriveState state = m_drivetrain.getState();
        Pose2d pose = state.Pose;
        ChassisSpeeds fieldSpeeds = ChassisSpeeds.fromRobotRelativeSpeeds(state.Speeds, pose.getRotation());

        // 2. Publish Telemetry every 20 ms
        m_pubRobotX.set(pose.getX());
        m_pubRobotY.set(pose.getY());
        m_pubRobotHeading.set(pose.getRotation().getRadians());
        m_pubVx.set(fieldSpeeds.vxMetersPerSecond);
        m_pubVy.set(fieldSpeeds.vyMetersPerSecond);
        m_pubOmega.set(fieldSpeeds.omegaRadiansPerSecond);
        m_pubHasPiece.set(m_mechanisms.hasGamePiece());
        m_pubIntakeOpen.set(m_mechanisms.isIntakeOpen());
        m_pubTelemHeartbeat.set(m_telemCounter);

        // 3. Publish current Command State
        m_pubEnabled.set(m_aiEnabled);
        m_pubGoalX.set(m_activeGoal.getX());
        m_pubGoalY.set(m_activeGoal.getY());
        m_pubGoalHeading.set(m_activeGoal.getRotation().getRadians());
        m_pubTaskMode.set(m_activeTaskMode);

        // 4. Update Python AI Heartbeat Watchdog
        long rxHeartbeat = m_subHeartbeat.get();
        if (rxHeartbeat > 0 && rxHeartbeat != m_lastRxHeartbeat) {
            m_lastRxHeartbeat = rxHeartbeat;
            m_lastHeartbeatTimeSec = now;
        }
    }

    /** Optional hook if your robot tracks up to 2 opponent robots via vision; pass -999 if untracked. */
    public void setOpponentObstacles(
        double obs1X, double obs1Y, double obs1Vx, double obs1Vy,
        double obs2X, double obs2Y, double obs2Vx, double obs2Vy
    ) {
        m_pubObs1X.set(obs1X);
        m_pubObs1Y.set(obs1Y);
        m_pubObs1Vx.set(obs1Vx);
        m_pubObs1Vy.set(obs1Vy);
        m_pubObs2X.set(obs2X);
        m_pubObs2Y.set(obs2Y);
        m_pubObs2Vx.set(obs2Vx);
        m_pubObs2Vy.set(obs2Vy);
    }

    /** True if the Python NT4 bridge heartbeat incremented within the last 100 ms. */
    public boolean isWatchdogHealthy() {
        return m_lastRxHeartbeat > 0
            && (Timer.getFPGATimestamp() - m_lastHeartbeatTimeSec) <= HEARTBEAT_TIMEOUT_SECONDS;
    }

    /** Returns latest inference time reported by onnxruntime (ms). */
    public double getInferenceLatencyMs() {
        return m_subInferenceMs.get();
    }

    /** Flip a Blue-origin Pose2d to the Red side if currently on Red alliance. */
    public static Pose2d flipIfRedAlliance(Pose2d bluePose) {
        boolean isRed = DriverStation.getAlliance().orElse(Alliance.Blue) == Alliance.Red;
        if (!isRed) {
            return bluePose;
        }
        return new Pose2d(
            FIELD_LENGTH_METERS - bluePose.getX(),
            FIELD_WIDTH_METERS - bluePose.getY(),
            bluePose.getRotation().plus(Rotation2d.kPi)
        );
    }

    /** Flip a Blue-origin Translation2d to the Red side if currently on Red alliance. */
    public static Translation2d flipIfRedAlliance(Translation2d bluePoint) {
        boolean isRed = DriverStation.getAlliance().orElse(Alliance.Blue) == Alliance.Red;
        if (!isRed) {
            return bluePoint;
        }
        return new Translation2d(FIELD_LENGTH_METERS - bluePoint.getX(), FIELD_WIDTH_METERS - bluePoint.getY());
    }

    /** Compute chassis heading so the FRONT (+X) intake faces `piecePoint` from `standPose`. */
    public static Pose2d aimFrontIntakeAt(Translation2d standPose, Translation2d piecePoint) {
        Rotation2d heading = piecePoint.minus(standPose).getAngle();
        return new Pose2d(piecePoint, heading);
    }

    /** Compute chassis heading so the REAR (-X) shooter aims toward `targetPoint` from `shootPosition`. */
    public static Pose2d aimRearShooterAt(Translation2d shootPosition, Translation2d targetPoint) {
        Rotation2d headingToTarget = targetPoint.minus(shootPosition).getAngle();
        // Rear (-X) faces target => Front (+X) faces target + 180 deg
        return new Pose2d(shootPosition, headingToTarget.plus(Rotation2d.kPi));
    }

    private void executeAIStep() {
        if (!isWatchdogHealthy()) {
            // Failsafe: brake/zero swerve and stop active actions if Python bridge stalls
            m_drivetrain.setControl(m_brakeRequest);
            return;
        }

        double vx = MathUtil.clamp(m_subTargetVx.get(), -MAX_LINEAR_VEL_MPS, MAX_LINEAR_VEL_MPS);
        double vy = MathUtil.clamp(m_subTargetVy.get(), -MAX_LINEAR_VEL_MPS, MAX_LINEAR_VEL_MPS);
        double omega = MathUtil.clamp(m_subTargetOmega.get(), -MAX_ANGULAR_VEL_RADPS, MAX_ANGULAR_VEL_RADPS);

        m_drivetrain.setControl(
            m_aiDriveRequest
                .withVelocityX(vx)
                .withVelocityY(vy)
                .withRotationalRate(omega)
        );

        // Execute mechanism commands requested by the RL policy
        boolean trigger = m_subTriggerMech.get();
        int mechAction = (int) m_subMechAction.get();

        if (m_subShoot.get() || (trigger && mechAction == MECH_SHOOT)) {
            m_mechanisms.shoot();
        } else if (m_subPass.get() || (trigger && mechAction == MECH_PASS)) {
            m_mechanisms.passPiece();
        } else if (m_subOpenIntake.get() || (trigger && mechAction == MECH_OPEN_INTAKE)) {
            m_mechanisms.openIntake();
        } else if (m_subCloseIntake.get() || mechAction == MECH_CLOSE_INTAKE) {
            m_mechanisms.closeIntake();
        }
    }

    private void stopAI() {
        m_aiEnabled = false;
        m_pubEnabled.set(false);
        m_drivetrain.setControl(
            m_aiDriveRequest.withVelocityX(0.0).withVelocityY(0.0).withRotationalRate(0.0)
        );
    }

    /**
     * Core WPILib Command that runs an AI task with automatic watchdog safety and
     * instant driver joystick override cancellation.
     *
     * @param blueGoal Target pose in Blue-Alliance coordinates
     * @param taskMode 0=DriveToPose, 1=IntakePiece, 2=ScorePiece, 3=PassPiece
     * @param autoFlipForAlliance Flip target coordinates automatically when on Red alliance
     * @param driverOverrideSupplier Returns true whenever the human driver moves sticks
     */
    public Command runAITaskCommand(
        Pose2d blueGoal,
        int taskMode,
        boolean autoFlipForAlliance,
        BooleanSupplier driverOverrideSupplier
    ) {
        return Commands.runOnce(() -> {
            m_activeGoal = autoFlipForAlliance ? flipIfRedAlliance(blueGoal) : blueGoal;
            m_activeTaskMode = taskMode;
            m_aiEnabled = true;
            m_pubEnabled.set(true);
            m_pubGoalX.set(m_activeGoal.getX());
            m_pubGoalY.set(m_activeGoal.getY());
            m_pubGoalHeading.set(m_activeGoal.getRotation().getRadians());
            m_pubTaskMode.set(m_activeTaskMode);
        })
        .andThen(Commands.run(this::executeAIStep, this, m_drivetrain))
        .until(driverOverrideSupplier)
        .finallyDo(interrupted -> stopAI());
    }

    /** Mode 0: Drive cleanly to target field pose. */
    public Command driveToPoseCommand(Pose2d blueGoal, boolean flipForRed, BooleanSupplier driverOverride) {
        return runAITaskCommand(blueGoal, MODE_DRIVE_TO_POSE, flipForRed, driverOverride);
    }

    /** Mode 1: Approach game piece front-first (+X), open intake, pick up, and close intake. */
    public Command intakePieceCommand(Pose2d bluePieceGoal, boolean flipForRed, BooleanSupplier driverOverride) {
        return runAITaskCommand(bluePieceGoal, MODE_INTAKE_PIECE, flipForRed, driverOverride);
    }

    /** Mode 2: Drive to shooting pose, aim rear (-X) shooter at target, settle, and Shoot. */
    public Command scoreAtTargetCommand(
        Translation2d blueShootPos,
        Translation2d blueTargetAim,
        boolean flipForRed,
        BooleanSupplier driverOverride
    ) {
        Pose2d scorePose = aimRearShooterAt(blueShootPos, blueTargetAim);
        return runAITaskCommand(scorePose, MODE_SCORE_PIECE, flipForRed, driverOverride);
    }

    /** Mode 3: Drive to pass pose, aim rear (-X) shooter toward pass zone, and Pass. */
    public Command passToZoneCommand(
        Translation2d bluePassPos,
        Translation2d bluePassZoneAim,
        boolean flipForRed,
        BooleanSupplier driverOverride
    ) {
        Pose2d passPose = aimRearShooterAt(bluePassPos, bluePassZoneAim);
        return runAITaskCommand(passPose, MODE_PASS_PIECE, flipForRed, driverOverride);
    }

    /*
     * =========================================================================
     * Limelight MegaTag2 Pose Fusion Reference (Add inside VisionSubsystem):
     * =========================================================================
     *   double yawDeg = drivetrain.getState().Pose.getRotation().getDegrees();
     *   double yawRate = drivetrain.getPigeon2().getAngularVelocityZWorld().getValueAsDouble();
     *   LimelightHelpers.SetRobotOrientation("limelight-front", yawDeg, yawRate, 0, 0, 0, 0);
     *   LimelightHelpers.SetRobotOrientation("limelight-rear",  yawDeg, yawRate, 0, 0, 0, 0);
     *
     *   var mt2Front = LimelightHelpers.getBotPoseEstimate_wpiBlue_MegaTag2("limelight-front");
     *   if (mt2Front != null && mt2Front.tagCount > 0 && Math.abs(yawRate) < 720.0) {
     *       drivetrain.addVisionMeasurement(
     *           mt2Front.pose,
     *           com.ctre.phoenix6.Utils.getCurrentTimeSeconds() - mt2Front.latencySeconds
     *       );
     *   }
     * =========================================================================
     */
}
