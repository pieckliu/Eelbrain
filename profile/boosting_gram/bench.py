"""Like-for-like comparison of Eelbrain's Cython boosting and the Cython Gram-matrix boosting prototype

usage: python bench.py DATA_NPZ NUM_THREADS N_REPEAT [OUT_NPZ]

Both implementations are compiled Cython with OpenMP, use float64 and the same number of threads,
and fit the same single train/validation split with error='l2', delta=mindelta=0.005, selective_stopping=0.
OUT_NPZ (optional) stores both kernels (used by bench_gpu_ridge_adam.py).
"""
import json
import sys
import time

import numpy as np

from eelbrain._trf import _boosting_opt as opt
from gram_opt import gram_setup, gram_boosting_runs


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    "Pearson correlation without BLAS (numpy's matrix product crashes in some environments)"
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def predict(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    "Convolve each channel's kernel ``h`` (n_y, n_x, n_lags) with ``x`` (n_x, n_times), restarting at the segment start"
    n_y, n_x, n_lags = h.shape
    y_pred = np.zeros((n_y, x.shape[1]))
    for j in range(n_x):
        for tau in range(n_lags):
            y_pred[:, tau:] += h[:, j, tau, None] * x[j, :x.shape[1] - tau]
    return y_pred


data_path, num_threads, n_repeat = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out_path = sys.argv[4] if len(sys.argv) > 4 else None
data = np.load(data_path)
x, y = np.ascontiguousarray(data['x']), np.ascontiguousarray(data['y'])
i_val, i_test, n_lags, delta = int(data['i_val']), int(data['i_test']), int(data['n_lags']), float(data['delta'])
n_x, n_times = x.shape
n_y = len(y)

# Eelbrain
train = np.array([[[0, i_val]]], np.int64)
validate = np.array([[[i_val, i_test]]], np.int64)
train_and_validate = np.array([[[0, i_test]]], np.int64)
eelbrain_times = []
for _ in range(n_repeat):
    t0 = time.perf_counter()
    hs, _ = opt.boosting_runs(y, x, np.zeros(n_x), train, validate, train_and_validate, np.zeros(n_x, np.int64), np.full(n_x, n_lags, np.int64), delta, delta, 2, 0, num_threads)
    eelbrain_times.append(time.perf_counter() - t0)
h_eelbrain = hs[0]

# Gram
setup_times, loop_times = [], []
for _ in range(n_repeat):
    t0 = time.perf_counter()
    c_train, g_train, e_train = gram_setup(y, x, 0, i_val, n_lags, num_threads)
    c_val, g_val, e_val = gram_setup(y, x, i_val, i_test, n_lags, num_threads)
    t1 = time.perf_counter()
    h_gram, n_steps = gram_boosting_runs(g_train, g_val, c_train, c_val, e_train, e_val, delta, num_threads)
    t2 = time.perf_counter()
    setup_times.append(t1 - t0)
    loop_times.append(t2 - t1)
h_gram = h_gram.reshape(n_y, n_x, n_lags)

# compare
x_test, y_test = x[:, i_test:], y[:, i_test:]
pred_eelbrain, pred_gram = predict(h_eelbrain, x_test), predict(h_gram, x_test)
t_eelbrain = float(np.median(eelbrain_times))
t_setup, t_loop = float(np.median(setup_times)), float(np.median(loop_times))
print(json.dumps({
    'n_y': n_y,
    'num_threads': num_threads,
    'eelbrain_s': eelbrain_times,
    'gram_setup_s': setup_times,
    'gram_loop_s': loop_times,
    'speedup_median': t_eelbrain / (t_setup + t_loop),
    'gram_steps_mean': float(n_steps.mean()),
    'gram_us_per_step_per_channel': 1e6 * t_loop * min(num_threads, n_y) / float(n_steps.sum()),
    'n_channels_identical': int(np.sum(np.all(np.isclose(h_gram, h_eelbrain, atol=1e-6), (1, 2)))),
    'r_h_gram_eelbrain': float(np.mean([correlation(a, b) for a, b in zip(h_gram, h_eelbrain)])),
    'test_r_eelbrain': float(np.mean([correlation(a, b) for a, b in zip(pred_eelbrain, y_test)])),
    'test_r_gram': float(np.mean([correlation(a, b) for a, b in zip(pred_gram, y_test)])),
}, indent=1))
if out_path:
    np.savez(out_path, h_eelbrain=h_eelbrain, h_gram=h_gram)
