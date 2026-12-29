"""
kalman_tracker.py — KalmanBoxTracker

A from-scratch 2-D Kalman filter that smooths bounding box positions
over time and predicts where an object will be in the next frame.

State vector  x = [cx, cy, w, h, vx, vy, vw, vh]
  cx, cy  — bounding box centre coordinates
  w,  h   — box width and height
  vx, vy  — velocity of centre
  vw, vh  — rate of change of width / height

Observation vector  z = [cx, cy, w, h]  (what YOLO gives us each frame)

This is a constant-velocity linear Kalman filter — the same kinematic
model used inside BoT-SORT, implemented here from first principles using
only numpy (no filterpy or scipy).

Maths reference
---------------
Predict:
    x_pred  = F @ x                 state transition
    P_pred  = F @ P @ F.T + Q       covariance prediction

Update:
    y       = z - H @ x_pred        innovation (measurement residual)
    S       = H @ P_pred @ H.T + R  innovation covariance
    K       = P_pred @ H.T @ inv(S) Kalman gain
    x_new   = x_pred + K @ y        corrected state
    P_new   = (I - K @ H) @ P_pred  corrected covariance

Usage
-----
    tracker = KalmanBoxTracker(initial_bbox)   # [cx, cy, w, h]
    for bbox in detections:
        pred  = tracker.predict()              # predicted bbox
        state = tracker.update(bbox)           # corrected bbox
"""

import random
import numpy as np


class KalmanBoxTracker:
    """
    Kalman filter for a single bounding box track.

    Parameters
    ----------
    initial_bbox : array-like, shape (4,)
        Initial bounding box [cx, cy, w, h].
    process_noise : float
        Scale factor for the process noise matrix Q.
        Higher → trust predictions less, react faster to measurements.
    measurement_noise : float
        Scale factor for the measurement noise matrix R.
        Higher → trust detections less, rely more on predictions.
    seed : int
        Seed for any random operations (reproducibility).
    """

    _count = 0  # class-level counter for unique track IDs

    def __init__(
        self,
        initial_bbox,
        process_noise: float = 1.0,
        measurement_noise: float = 10.0,
        seed: int = 42,
    ):
        random.seed(seed)
        np.random.seed(seed)

        KalmanBoxTracker._count += 1
        self.track_id = KalmanBoxTracker._count

        self.process_noise    = process_noise
        self.measurement_noise = measurement_noise
        self.hits             = 0    # total successful updates
        self.frames_since_update = 0

        # ── State dimension: 8  (cx, cy, w, h, vx, vy, vw, vh)
        # ── Observation dim: 4  (cx, cy, w, h)
        dim_x, dim_z = 8, 4

        # State transition matrix F  (constant velocity model)
        # cx_new = cx + vx·dt,  w_new = w + vw·dt   (dt=1 frame)
        self.F = np.eye(dim_x)
        for i in range(dim_z):
            self.F[i, i + dim_z] = 1.0   # couple position with velocity

        # Observation matrix H  (we observe position/size, not velocity)
        self.H = np.zeros((dim_z, dim_x))
        for i in range(dim_z):
            self.H[i, i] = 1.0

        # Process noise covariance Q
        self.Q = np.eye(dim_x) * process_noise
        self.Q[dim_z:, dim_z:] *= 0.01   # velocity noise smaller

        # Measurement noise covariance R
        self.R = np.eye(dim_z) * measurement_noise

        # Initial state covariance P  (high uncertainty at start)
        self.P = np.eye(dim_x) * 10.0
        self.P[dim_z:, dim_z:] *= 100.0  # high velocity uncertainty

        # Initial state estimate x
        self.x = np.zeros((dim_x, 1))
        self.x[:dim_z] = np.array(initial_bbox, dtype=float).reshape(dim_z, 1)

        # History for analysis / plotting
        self.raw_history:       list = [list(initial_bbox)]
        self.smoothed_history:  list = [list(initial_bbox)]
        self.predicted_history: list = [list(initial_bbox)]

    # ── predict ───────────────────────────────────────────────────────────────

    def predict(self) -> np.ndarray:
        """
        Advance the state one time step without a new measurement.

        Returns
        -------
        np.ndarray, shape (4,)
            Predicted bounding box [cx, cy, w, h].
        """
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.frames_since_update += 1

        pred_bbox = self.x[:4].flatten()
        self.predicted_history.append(pred_bbox.tolist())
        return pred_bbox

    # ── update ────────────────────────────────────────────────────────────────

    def update(self, bbox) -> np.ndarray:
        """
        Correct the state with a new measurement.

        Parameters
        ----------
        bbox : array-like, shape (4,)
            Observed bounding box [cx, cy, w, h].

        Returns
        -------
        np.ndarray, shape (4,)
            Corrected (smoothed) bounding box [cx, cy, w, h].
        """
        z = np.array(bbox, dtype=float).reshape(4, 1)

        # Innovation
        y = z - self.H @ self.x

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # State update
        self.x = self.x + K @ y

        # Covariance update  (Joseph form for numerical stability)
        I  = np.eye(self.x.shape[0])
        IKH = I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T

        self.hits += 1
        self.frames_since_update = 0

        smoothed_bbox = self.x[:4].flatten()
        self.raw_history.append(list(bbox))
        self.smoothed_history.append(smoothed_bbox.tolist())
        return smoothed_bbox

    # ── accessors ─────────────────────────────────────────────────────────────

    @property
    def state(self) -> np.ndarray:
        """Full state vector [cx, cy, w, h, vx, vy, vw, vh]."""
        return self.x.flatten()

    @property
    def velocity(self) -> np.ndarray:
        """Current velocity estimate [vx, vy, vw, vh]."""
        return self.x[4:].flatten()

    # ── overridden ────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        pos = self.x[:4].flatten()
        return (
            f"KalmanBoxTracker(id={self.track_id}, "
            f"pos=[{pos[0]:.1f},{pos[1]:.1f},{pos[2]:.1f},{pos[3]:.1f}], "
            f"hits={self.hits})"
        )
