"""Generate synthetic TRF data for the boosting benchmarks

usage: python make_data.py OUT_NPZ N_CHANNELS

100 Hz, 10 min; 2 normalized predictors (envelope-like, onset-like); 0-500 ms kernels (50 lags);
each channel = convolution with a random mix of two smooth components + noise (signal:noise SD 1:3), normalized.
Segments: train 0-70 %, validate 70-85 %, test 85-100 %.
"""
import sys

import numpy as np


def smooth(signal: np.ndarray, n: int) -> np.ndarray:
    window = np.hanning(n)
    return np.convolve(signal, window / window.sum(), 'same')


def make_data(n_y: int, seed: int = 0) -> dict:
    """Synthetic predictors, responses and true kernels

    Parameters
    ----------
    n_y
        Number of response channels.
    seed
        Random seed.
    """
    rng = np.random.default_rng(seed)
    fs = 100
    n_times = 60000
    n_lags = 50
    lags = np.arange(n_lags) / fs
    envelope = np.abs(smooth(rng.standard_normal(n_times), 15)) + 0.2 * np.abs(smooth(rng.standard_normal(n_times), 60))
    onsets = smooth((rng.random(n_times) < 0.02).astype(float) * rng.random(n_times), 3)
    x = np.vstack([envelope, onsets])
    x = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    component_1 = np.exp(-((lags - 0.10) / 0.025) ** 2) - 0.6 * np.exp(-((lags - 0.20) / 0.04) ** 2)
    component_2 = 0.8 * np.exp(-((lags - 0.05) / 0.015) ** 2) - np.exp(-((lags - 0.15) / 0.03) ** 2)
    h_true = np.empty((n_y, 2, n_lags))
    for i_y in range(n_y):
        weights = rng.standard_normal(4)
        h_true[i_y, 0] = weights[0] * component_1 + weights[1] * component_2
        h_true[i_y, 1] = weights[2] * component_1 + weights[3] * component_2
    y_signal = np.array([sum(np.convolve(x[j], h_true[i_y, j])[:n_times] for j in range(2)) for i_y in range(n_y)])
    y_signal /= y_signal.std(1, keepdims=True)
    y = y_signal + 3 * rng.standard_normal((n_y, n_times))
    y = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)
    return {
        'x': np.ascontiguousarray(x),
        'y': np.ascontiguousarray(y),
        'h_true': h_true,
        'i_val': int(n_times * 0.70),
        'i_test': int(n_times * 0.85),
        'n_lags': n_lags,
        'delta': 0.005,
    }


if __name__ == '__main__':
    out_path, n_channels = sys.argv[1], int(sys.argv[2])
    np.savez(out_path, **make_data(n_channels))
