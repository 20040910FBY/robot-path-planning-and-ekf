import math
import numpy as np
import rclpy

from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped
from nav_msgs.msg import Odometry


#  EKF CORE BEGIN
def wrap_pi(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def ekf_predict(x, P, v, omega, dt, Q):
    """Unicycle prediction with Jacobian covariance propagation.

    x'     = x + v*cos(theta)*dt
    y'     = y + v*sin(theta)*dt
    theta' = wrap(theta + omega*dt)
    P'     = G P G^T + Q,  G = d f / d x
    """
    theta = float(x[2])
    x_new = np.array(
        [
            x[0] + v * np.cos(theta) * dt,
            x[1] + v * np.sin(theta) * dt,
            wrap_pi(theta + omega * dt),
        ],
        dtype=float,
    )

    G = np.array(
        [
            [1.0, 0.0, -v * np.sin(theta) * dt],
            [0.0, 1.0, v * np.cos(theta) * dt],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    P_new = G @ P @ G.T + Q
    P_new = 0.5 * (P_new + P_new.T)
    return x_new, P_new


def ekf_correct_gps(x, P, z, R):
    """GPS position update, H picks x and y; Joseph form keeps P SPD.

    Returns (x_new, P_new, nis); nis is the normalised innovation squared.
    """
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    innovation = np.asarray(z, dtype=float) - H @ x
    S = H @ P @ H.T + R
    # K = P H^T S^-1, solved without an explicit inverse.
    K = np.linalg.solve(S.T, (P @ H.T).T).T
    x_new = x + K @ innovation
    x_new[2] = wrap_pi(x_new[2])
    A = np.eye(3) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    P_new = 0.5 * (P_new + P_new.T)
    nis = float(innovation @ np.linalg.solve(S, innovation))
    return x_new, P_new, nis
#  EKF CORE END


def wrap_angle(angle):
    return (angle + np.pi) % (2*np.pi) - np.pi


def yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w*q.z + q.x*q.y),
        1.0 - 2.0 * (q.y*q.y + q.z*q.z)
    )


class KalmanFilter(Node):

    def __init__(self):
        super().__init__('kalman_filter')

        self.declare_parameter('student_name', 'student')
        self.declare_parameter('level', 'beng')

        self.level = self.get_parameter('level').value

        # Robot state: [x, y, theta]
        self.x = np.zeros((3, 1))

        # State covariance
        self.P = np.eye(3)

        # TODO:
        # Tune process noise covariance Q.
        # Q is a per-second intensity here; the loop uses Q * dt.
        self.Q = np.diag([0.02, 0.02, 0.004])

        # TODO:
        # Tune GPS measurement covariance.
        # fake_sensors uses gps_sigma = 0.15 m; 0.17 m is conservative.
        self.R_gps = np.diag([0.17**2, 0.17**2])

        # TODO MSc:
        # Tune noisy odometry measurement covariance.
        self.R_odom = np.diag([1.0, 1.0, 0.4])

        self.v = 0.0
        self.omega = 0.0

        self.gps_measurement = None
        self.odom_measurement = None

        self.create_subscription(
            Twist,
            '/cmd_vel',
            self.cmd_callback,
            10
        )

        self.create_subscription(
            PoseStamped,
            '/gps',
            self.gps_callback,
            10
        )

        if self.level == 'msc':
            self.create_subscription(
                Odometry,
                '/odom1',
                self.odom_callback,
                10
            )

        self.publisher = self.create_publisher(
            Odometry,
            '/kalman/odom',
            10
        )

        self.previous_time = None

        self.create_timer(0.1, self.update_kalman)

        self.get_logger().info(
            f'Kalman template started: {self.level}'
        )

    def cmd_callback(self, msg):
        self.v = float(msg.linear.x)
        self.omega = float(msg.angular.z)

    def gps_callback(self, msg):
        self.gps_measurement = np.array([
            [msg.pose.position.x],
            [msg.pose.position.y]
        ])

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        self.odom_measurement = np.array([
            [p.x],
            [p.y],
            [yaw_from_quaternion(q)]
        ])

    def update_kalman(self):
        """
        Main Kalman filter loop.

        BEng:
            Prediction from cmd_vel.
            Correction using GPS.

        MSc:
            Prediction from cmd_vel.
            Correction using GPS and odom1.
        """

        now = self.get_clock().now()

        if self.previous_time is None:
            self.previous_time = now
            return

        dt = (
            now - self.previous_time
        ).nanoseconds * 1e-9

        self.previous_time = now

        if dt <= 0.0 or dt > 1.0:
            return

        # ====================================
        # 1. PREDICTION
        # ====================================

        # TODO:
        #
        # Use differential-drive kinematics.
        #
        # x_next = x + v*cos(theta)*dt
        # y_next = y + v*sin(theta)*dt
        # theta_next = theta + omega*dt
        #
        # Calculate predicted state x_pred.
        #
        # Calculate motion Jacobian F.
        #
        # Calculate predicted covariance P_pred.

        x = self.x[0,0]
        y = self.x[1,0]
        theta = self.x[2,0]
        v = self.v
        omega = self.omega

        # Implemented: nonlinear prediction + analytic motion Jacobian.
        x_pred, P_pred = ekf_predict(
            np.array([x, y, theta]),
            self.P,
            v,
            omega,
            dt,
            self.Q * dt
        )

        self.x = x_pred.reshape(3, 1)
        self.P = P_pred

        # ====================================
        # 2. GPS CORRECTION
        # ====================================

        if self.gps_measurement is not None:

            z_gps = self.gps_measurement.copy()

            # Consume each GPS measurement once.
            self.gps_measurement = None

            # TODO:
            #
            # Define GPS measurement matrix H.
            #
            # Calculate innovation.
            # Calculate innovation covariance.
            # Calculate Kalman gain.
            #
            # Correct self.x and self.P.

            # Implemented: H picks x,y; Joseph form covariance update.
            x_corrected, P_corrected, _ = ekf_correct_gps(
                self.x.reshape(3),
                self.P,
                z_gps.reshape(2),
                self.R_gps
            )

            self.x = x_corrected.reshape(3, 1)
            self.P = P_corrected

        # ====================================
        # 3. MSc: ODOMETRY CORRECTION
        # ====================================

        if (
            self.level == 'msc'
            and self.odom_measurement is not None
        ):

            z_odom = self.odom_measurement.copy()
            self.odom_measurement = None

            # TODO MSc:
            #
            # Correct using noisy odometry:
            # x, y, theta.
            #
            # Remember to normalise angular
            # innovations.

            # Out of scope for the BEng submission.

        self.publish_estimate()

    def publish_estimate(self):
        msg = Odometry()

        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'odom'
        msg.child_frame_id = 'base_link_kalman'

        msg.pose.pose.position.x = float(self.x[0, 0])
        msg.pose.pose.position.y = float(self.x[1, 0])

        theta = float(self.x[2, 0])

        msg.pose.pose.orientation.z = math.sin(theta / 2)
        msg.pose.pose.orientation.w = math.cos(theta / 2)

        self.publisher.publish(msg)


def main():
    rclpy.init()
    node = KalmanFilter()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
