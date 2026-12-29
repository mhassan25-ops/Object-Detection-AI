"""
count_regression.py — CountRegressor

Simple linear regression that predicts cumulative object count
from elapsed time (seconds into the video).

Motivation
----------
Once we have a time-series of cumulative counts (one per frame), we can
ask: "Given that 30 seconds have elapsed, how many objects do we expect
to have been counted?" and "If this rate continues, how many will pass
in the next 2 minutes?"

Two models are compared on the same train/test split (Lab 11 requirement):
  1. Simple Linear Regression   y = a·t + b
  2. Polynomial Regression      y = a·t² + b·t + c   (degree=2)

Both are implemented from scratch using the closed-form Normal Equation
(no sklearn dependency), keeping the code explainable line by line.

Evaluation metrics: RMSE and MAE on the held-out test set.

Usage
-----
    reg = CountRegressor(degree=1)        # linear
    reg.fit(times, counts)                # times and counts are lists
    pred = reg.predict([45.0, 60.0])      # predict at t=45s, t=60s
    print(reg.rmse, reg.mae)
    print(reg.summary())

    # compare linear vs polynomial
    lin  = CountRegressor(degree=1).fit(times, counts)
    poly = CountRegressor(degree=2).fit(times, counts)
    CountRegressor.compare(lin, poly)
"""

import random
import math
from typing import List, Optional, Tuple
import numpy as np


class CountRegressor:
    """
    Polynomial regression for cumulative object count vs time.

    Implements the Normal Equation:  θ = (XᵀX)⁻¹ Xᵀ y

    Parameters
    ----------
    degree : int
        Polynomial degree. 1 = simple linear, 2 = quadratic.
    test_fraction : float
        Fraction of data held out for evaluation (default 0.2 = 20%).
    seed : int
        Seed for the random train/test split.
    """

    def __init__(
        self,
        degree:        int   = 1,
        test_fraction: float = 0.2,
        seed:          int   = 42,
    ):
        random.seed(seed)
        np.random.seed(seed)

        self.degree        = degree
        self.test_fraction = test_fraction
        self.seed          = seed

        self._theta: Optional[np.ndarray] = None   # learned coefficients

        # Stored after fit
        self.train_times:  Optional[np.ndarray] = None
        self.train_counts: Optional[np.ndarray] = None
        self.test_times:   Optional[np.ndarray] = None
        self.test_counts:  Optional[np.ndarray] = None
        self.test_preds:   Optional[np.ndarray] = None

        self.rmse: Optional[float] = None
        self.mae:  Optional[float] = None
        self.r2:   Optional[float] = None

    # ── feature matrix ────────────────────────────────────────────────────────

    def _build_X(self, times: np.ndarray) -> np.ndarray:
        """
        Build the Vandermonde feature matrix for polynomial regression.

        Row i = [1, t_i, t_i², ..., t_i^degree]
        """
        n = len(times)
        X = np.ones((n, self.degree + 1))
        for d in range(1, self.degree + 1):
            X[:, d] = times ** d
        return X

    # ── fit ───────────────────────────────────────────────────────────────────

    def fit(self, times: List[float], counts: List[float]) -> "CountRegressor":
        """
        Fit the model using the Normal Equation on a train split.

        Parameters
        ----------
        times  : list of float — elapsed seconds at each sample
        counts : list of float — cumulative confirmed count at each sample

        Returns
        -------
        self  (for chaining)
        """
        t = np.array(times,  dtype=float)
        y = np.array(counts, dtype=float)

        # Random train/test split
        n         = len(t)
        n_test    = max(1, int(n * self.test_fraction))
        rng       = np.random.default_rng(self.seed)
        idx       = rng.permutation(n)
        test_idx  = idx[:n_test]
        train_idx = idx[n_test:]

        t_train, y_train = t[train_idx], y[train_idx]
        t_test,  y_test  = t[test_idx],  y[test_idx]

        # Normal Equation: θ = (XᵀX)⁻¹ Xᵀ y
        X_train = self._build_X(t_train)
        XtX     = X_train.T @ X_train
        Xty     = X_train.T @ y_train

        # Use pseudoinverse for numerical stability
        self._theta = np.linalg.pinv(XtX) @ Xty

        # Evaluate on test set
        X_test          = self._build_X(t_test)
        self.test_preds = X_test @ self._theta

        residuals       = y_test - self.test_preds
        self.rmse       = float(np.sqrt(np.mean(residuals ** 2)))
        self.mae        = float(np.mean(np.abs(residuals)))

        ss_res          = np.sum(residuals ** 2)
        ss_tot          = np.sum((y_test - y_test.mean()) ** 2)
        self.r2         = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        self.train_times  = t_train
        self.train_counts = y_train
        self.test_times   = t_test
        self.test_counts  = y_test

        return self

    # ── predict ───────────────────────────────────────────────────────────────

    def predict(self, times) -> np.ndarray:
        """
        Predict cumulative count at given time(s).

        Parameters
        ----------
        times : float or list of float — query time(s) in seconds

        Returns
        -------
        np.ndarray of predicted counts (clipped to ≥ 0)
        """
        if self._theta is None:
            raise RuntimeError("Call fit() before predict().")
        t   = np.atleast_1d(np.array(times, dtype=float))
        X   = self._build_X(t)
        out = X @ self._theta
        return np.clip(out, 0, None)

    def forecast(self, extra_seconds: float) -> float:
        """
        Forecast cumulative count after `extra_seconds` beyond last observed time.

        Parameters
        ----------
        extra_seconds : float

        Returns
        -------
        float — predicted count
        """
        if self.train_times is None:
            raise RuntimeError("Call fit() first.")
        last_t = float(np.max(self.train_times))
        return float(self.predict([last_t + extra_seconds])[0])

    # ── summary ───────────────────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable model summary string."""
        if self._theta is None:
            return "CountRegressor — not fitted"

        terms = []
        for d, coef in enumerate(self._theta):
            if d == 0:
                terms.append(f"{coef:.4f}")
            elif d == 1:
                terms.append(f"{coef:+.4f}·t")
            else:
                terms.append(f"{coef:+.4f}·t^{d}")

        eq   = "count = " + " ".join(terms)
        name = f"Degree-{self.degree} Polynomial" if self.degree > 1 else "Linear"
        return (
            f"{name} Regression\n"
            f"  Equation : {eq}\n"
            f"  Test RMSE: {self.rmse:.4f}\n"
            f"  Test MAE : {self.mae:.4f}\n"
            f"  Test R²  : {self.r2:.4f}\n"
            f"  Train n  : {len(self.train_times)}, Test n: {len(self.test_times)}"
        )

    # ── comparison ────────────────────────────────────────────────────────────

    @staticmethod
    def compare(model1: "CountRegressor", model2: "CountRegressor") -> None:
        """
        Print a side-by-side comparison of two fitted CountRegressor models.
        """
        print("=" * 55)
        print(f"{'Metric':<20} {'Model 1':>15} {'Model 2':>15}")
        print("-" * 55)
        name1 = f"Degree-{model1.degree}"
        name2 = f"Degree-{model2.degree}"
        print(f"{'Model':<20} {name1:>15} {name2:>15}")
        print(f"{'RMSE':<20} {model1.rmse:>15.4f} {model2.rmse:>15.4f}")
        print(f"{'MAE':<20} {model1.mae:>15.4f} {model2.mae:>15.4f}")
        print(f"{'R²':<20} {model1.r2:>15.4f} {model2.r2:>15.4f}")
        winner_rmse = name1 if model1.rmse <= model2.rmse else name2
        print(f"\n  Lower RMSE → {winner_rmse}")
        print("=" * 55)

    # ── overridden ────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "fitted" if self._theta is not None else "not fitted"
        return (
            f"CountRegressor(degree={self.degree}, "
            f"test_fraction={self.test_fraction}, "
            f"status={status})"
        )
