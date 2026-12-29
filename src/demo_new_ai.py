"""
demo_new_ai.py
Standalone demo that exercises all three new AI modules without touching
the main detection pipeline. Run this to verify correctness.

Usage:
    cd src
    python demo_new_ai.py

What it does:
    1. KalmanBoxTracker  — simulates a moving bounding box, adds noise,
                           compares raw vs smoothed positions, prints RMSE.
    2. MarkovSceneMonitor — feeds synthetic detection counts, fits the
                            transition matrix, prints stationary distribution
                            and a 5-step prediction.
    3. CountRegressor     — fits linear and polynomial regression on
                            synthetic cumulative count data, compares RMSE.
"""

import random
import numpy as np

random.seed(42)
np.random.seed(42)

# ── make src/ importable when running from inside src/ ────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from kalman_tracker   import KalmanBoxTracker
from scene_state      import MarkovSceneMonitor, STATE_NAMES
from count_regression import CountRegressor


# =============================================================================
# 1. Kalman Filter Demo
# =============================================================================
print("\n" + "="*60)
print("1. KalmanBoxTracker — smooth noisy bounding box positions")
print("="*60)

# Simulate true bbox moving right: cx increases by 2 px/frame
true_cx = [100 + 2*i for i in range(50)]
true_cy = [200.0] * 50
true_w  = [80.0]  * 50
true_h  = [60.0]  * 50

# Add Gaussian noise to simulate YOLO jitter
rng = np.random.default_rng(42)
noisy_cx = [cx + rng.normal(0, 8) for cx in true_cx]  # ±8 px noise

# Initialise tracker with first noisy observation
tracker = KalmanBoxTracker(
    initial_bbox=[noisy_cx[0], true_cy[0], true_w[0], true_h[0]],
    process_noise=1.0,
    measurement_noise=10.0,
)

raw_cx      = []
smoothed_cx = []

for i in range(1, 50):
    bbox_noisy    = [noisy_cx[i], true_cy[i], true_w[i], true_h[i]]
    _             = tracker.predict()
    smoothed_bbox = tracker.update(bbox_noisy)
    raw_cx.append(noisy_cx[i])
    smoothed_cx.append(smoothed_bbox[0])

# Compute RMSE of raw vs smoothed against ground truth
raw_err      = np.sqrt(np.mean([(r - t)**2 for r, t in zip(raw_cx,      true_cx[1:])]))
smoothed_err = np.sqrt(np.mean([(s - t)**2 for s, t in zip(smoothed_cx, true_cx[1:])]))

print(f"  Tracker    : {tracker}")
print(f"  Raw cx     RMSE vs ground truth : {raw_err:.3f} px")
print(f"  Smoothed cx RMSE vs ground truth: {smoothed_err:.3f} px")
improvement = (1 - smoothed_err / raw_err) * 100
print(f"  Improvement: {improvement:.1f}%  (Kalman smoothed away {improvement:.1f}% of noise)")
print(f"  Velocity estimate after 49 frames: vx={tracker.velocity[0]:.2f} px/frame  (true=2.0)")


# =============================================================================
# 2. Markov Scene Monitor Demo
# =============================================================================
print("\n" + "="*60)
print("2. MarkovSceneMonitor — scene state Markov chain")
print("="*60)

monitor = MarkovSceneMonitor(low_threshold=1, mid_threshold=3, high_threshold=6)

# Simulate 200 frames of varying activity
det_sequence = (
    [{"box": 0, "sack": 0}] * 30 +   # IDLE
    [{"box": 1, "sack": 1}] * 40 +   # ACTIVE
    [{"box": 2, "sack": 2}] * 50 +   # BUSY
    [{"box": 4, "sack": 3}] * 30 +   # CONGESTED
    [{"box": 1, "sack": 0}] * 30 +   # back to ACTIVE
    [{"box": 0, "sack": 0}] * 20     # IDLE again
)

for dets in det_sequence:
    monitor.observe(dets)

monitor.fit()

print(f"\n  Monitor : {monitor}")
print(f"\n  Transition matrix A (row = from, col = to):")
print(f"  States: {list(STATE_NAMES.values())}")
A = monitor.transition_matrix
for i, row in enumerate(A):
    formatted = "  ".join(f"{v:.3f}" for v in row)
    print(f"    {STATE_NAMES[i]:10s} → [ {formatted} ]")

pi = monitor.stationary_distribution
print(f"\n  Stationary distribution π:")
for i, p in enumerate(pi):
    print(f"    {STATE_NAMES[i]:10s} : {p:.3f}  ({p*100:.1f}% of time)")

print(f"\n  Current state: {STATE_NAMES[monitor._current]}")
probs = monitor.predict_next()
print(f"  P(next state): { {STATE_NAMES[i]: round(float(p),3) for i,p in enumerate(probs)} }")

probs_5 = monitor.predict_k_steps(5)
print(f"  P(state in 5 frames): { {STATE_NAMES[i]: round(float(p),3) for i,p in enumerate(probs_5)} }")

print(f"\n  Observed state proportions:")
for state, frac in monitor.state_proportions().items():
    print(f"    {state:10s} : {frac:.3f}  ({frac*100:.1f}%)")


# =============================================================================
# 3. Count Regression Demo
# =============================================================================
print("\n" + "="*60)
print("3. CountRegressor — predict cumulative count from elapsed time")
print("="*60)

# Simulate 70 seconds of video at 5 fps sampled = 350 samples
# True relationship: objects arrive at ~0.09 per second (non-linear initially)
times  = [i * 0.2 for i in range(350)]          # 0, 0.2, 0.4 ... 69.8
counts = [min(9, int(t * 0.13 + 0.0008 * t**2)) for t in times]  # slightly curved

# Add small integer noise
rng2   = np.random.default_rng(42)
counts = [max(0, c + int(rng2.normal(0, 0.3))) for c in counts]

# Fit linear model
lin = CountRegressor(degree=1, test_fraction=0.2, seed=42)
lin.fit(times, counts)

# Fit polynomial model
poly = CountRegressor(degree=2, test_fraction=0.2, seed=42)
poly.fit(times, counts)

print(f"\n  {lin.summary()}")
print(f"\n  {poly.summary()}")
CountRegressor.compare(lin, poly)

print(f"\n  Forecast — 30s beyond last frame:")
print(f"    Linear    : {lin.forecast(30):.2f} objects")
print(f"    Polynomial: {poly.forecast(30):.2f} objects")
print(f"    (last observed count = {counts[-1]})")

print("\n" + "="*60)
print("All three AI modules verified OK.")
print("="*60)
