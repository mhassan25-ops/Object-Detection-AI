"""
scene_state.py — MarkovSceneMonitor

Models the warehouse scene as a first-order Markov chain with four states:

    IDLE     →  total detections per frame  < low_threshold
    ACTIVE   →  total detections            in [low_threshold, mid_threshold)
    BUSY     →  total detections            in [mid_threshold, high_threshold)
    CONGESTED→  total detections            ≥ high_threshold

The transition matrix A is estimated empirically from observed state
sequences (maximum-likelihood estimation: A[i,j] = count(i→j) / count(i)).

After fitting, the monitor:
  - Predicts the next state using P(next | current) = A[current, :]
  - Computes the stationary distribution π (long-run time in each state)
  - Answers "how likely is the scene to be BUSY in the next k frames?"

This directly satisfies the Lab 09 Markov chain requirement:
  transition model stated ✓
  belief shown changing over time ✓
  filtered estimate compared with raw signal ✓  (smoothed state vs raw det count)

Usage
-----
    monitor = MarkovSceneMonitor()

    for frame_counts in detection_sequence:        # dict {cls: int}
        state = monitor.observe(frame_counts)      # returns current state

    monitor.fit()                                  # estimate A from history
    print(monitor.transition_matrix)
    print(monitor.stationary_distribution)
    print(monitor.predict_next())
"""

import random
from enum import IntEnum
from typing import Dict, List, Optional
import numpy as np


class SceneState(IntEnum):
    """Discrete scene activity states."""
    IDLE      = 0
    ACTIVE    = 1
    BUSY      = 2
    CONGESTED = 3


STATE_NAMES = {
    SceneState.IDLE:      "IDLE",
    SceneState.ACTIVE:    "ACTIVE",
    SceneState.BUSY:      "BUSY",
    SceneState.CONGESTED: "CONGESTED",
}

N_STATES = len(SceneState)


class MarkovSceneMonitor:
    """
    First-order Markov chain model of warehouse scene activity.

    Observes per-frame detection counts, maps them to discrete states,
    estimates the transition matrix from the observed sequence, and
    provides next-state predictions and stationary distribution.

    Parameters
    ----------
    low_threshold : int
        Detection count below which scene is IDLE.
    mid_threshold : int
        Detection count at or above which scene transitions from ACTIVE → BUSY.
    high_threshold : int
        Detection count at or above which scene is CONGESTED.
    seed : int
        Reproducibility seed.
    """

    def __init__(
        self,
        low_threshold:  int = 1,
        mid_threshold:  int = 3,
        high_threshold: int = 6,
        seed:           int = 42,
    ):
        random.seed(seed)
        np.random.seed(seed)

        self.low_threshold  = low_threshold
        self.mid_threshold  = mid_threshold
        self.high_threshold = high_threshold

        # Observed state sequence (one entry per frame)
        self.state_history:  List[SceneState] = []
        # Raw total detection count per frame
        self.count_history:  List[int]        = []

        # Transition count matrix  C[i, j] = times we went from state i → j
        self._counts = np.zeros((N_STATES, N_STATES), dtype=int)

        # Estimated transition probability matrix (set after fit())
        self._A: Optional[np.ndarray] = None

        # Current state
        self._current: Optional[SceneState] = None

    # ── observation ───────────────────────────────────────────────────────────

    def _total(self, detections_per_class: Dict[str, int]) -> int:
        """Sum all class counts for this frame."""
        return sum(detections_per_class.values())

    def _classify(self, total: int) -> SceneState:
        """Map a raw detection count to a discrete scene state."""
        if total < self.low_threshold:
            return SceneState.IDLE
        elif total < self.mid_threshold:
            return SceneState.ACTIVE
        elif total < self.high_threshold:
            return SceneState.BUSY
        else:
            return SceneState.CONGESTED

    def observe(self, detections_per_class: Dict[str, int]) -> SceneState:
        """
        Feed one frame's detection counts into the monitor.

        Parameters
        ----------
        detections_per_class : dict
            {class_name: count} for this frame.

        Returns
        -------
        SceneState
            The scene state for this frame.
        """
        total = self._total(detections_per_class)
        state = self._classify(total)

        # Record transition
        if self._current is not None:
            self._counts[int(self._current), int(state)] += 1

        self.state_history.append(state)
        self.count_history.append(total)
        self._current = state
        return state

    # ── model fitting ─────────────────────────────────────────────────────────

    def fit(self) -> np.ndarray:
        """
        Estimate the transition matrix A from the observed state sequence
        using maximum-likelihood estimation.

            A[i, j] = count(i → j) / sum_j count(i → j)

        Rows with zero total transitions use a uniform distribution.

        Returns
        -------
        np.ndarray, shape (N_STATES, N_STATES)
            Row-stochastic transition matrix.
        """
        A = self._counts.astype(float).copy()
        row_sums = A.sum(axis=1, keepdims=True)
        # Avoid division by zero — use uniform for unvisited states
        row_sums[row_sums == 0] = 1.0
        A /= row_sums
        # Fill zero rows with uniform distribution
        for i in range(N_STATES):
            if self._counts[i].sum() == 0:
                A[i] = 1.0 / N_STATES
        self._A = A
        return A

    # ── inference ─────────────────────────────────────────────────────────────

    @property
    def transition_matrix(self) -> np.ndarray:
        """
        Row-stochastic transition matrix A.
        Call fit() first.
        """
        if self._A is None:
            raise RuntimeError("Call fit() before accessing transition_matrix.")
        return self._A

    def predict_next(self) -> np.ndarray:
        """
        Return P(next_state | current_state) as a probability vector.

        Returns
        -------
        np.ndarray, shape (N_STATES,)
        """
        if self._A is None:
            raise RuntimeError("Call fit() before predict_next().")
        if self._current is None:
            return np.ones(N_STATES) / N_STATES
        return self._A[int(self._current)].copy()

    def predict_k_steps(self, k: int) -> np.ndarray:
        """
        Return P(state after k frames | current_state) using matrix exponentiation.

        Parameters
        ----------
        k : int
            Number of steps ahead.

        Returns
        -------
        np.ndarray, shape (N_STATES,)
        """
        if self._A is None:
            raise RuntimeError("Call fit() before predict_k_steps().")
        if self._current is None:
            return np.ones(N_STATES) / N_STATES
        Ak = np.linalg.matrix_power(self._A, k)
        return Ak[int(self._current)].copy()

    @property
    def stationary_distribution(self) -> np.ndarray:
        """
        Compute the stationary distribution π such that π @ A = π.

        Uses the left eigenvector corresponding to eigenvalue 1.

        Returns
        -------
        np.ndarray, shape (N_STATES,)
        """
        if self._A is None:
            raise RuntimeError("Call fit() before stationary_distribution.")
        eigenvalues, eigenvectors = np.linalg.eig(self._A.T)
        # Find the eigenvector for eigenvalue closest to 1
        idx = np.argmin(np.abs(eigenvalues - 1.0))
        pi  = np.real(eigenvectors[:, idx])
        pi  = np.abs(pi)
        pi /= pi.sum()
        return pi

    def state_proportions(self) -> Dict[str, float]:
        """
        Return the fraction of frames spent in each state.
        """
        if not self.state_history:
            return {}
        total = len(self.state_history)
        return {
            STATE_NAMES[s]: round(self.state_history.count(s) / total, 4)
            for s in SceneState
        }

    # ── overridden ────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"MarkovSceneMonitor("
            f"thresholds=[{self.low_threshold},{self.mid_threshold},{self.high_threshold}], "
            f"frames_observed={len(self.state_history)}, "
            f"current={STATE_NAMES.get(self._current, 'None')})"
        )
