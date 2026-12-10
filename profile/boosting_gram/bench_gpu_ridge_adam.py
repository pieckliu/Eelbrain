"""PyTorch prototypes compared with Eelbrain boosting: batched GPU boosting, closed-form ridge, gradient descent (Adam)

usage: python bench_gpu_ridge_adam.py DATA_NPZ H_NPZ [--sweep]

DATA_NPZ from make_data.py, H_NPZ from bench.py (Eelbrain kernels, for comparison).
Requires PyTorch with CUDA; runs in an environment without Eelbrain.
"""
import json
import sys
import time

import numpy as np
import torch

data = np.load(sys.argv[1])
h_eelbrain = np.load(sys.argv[2])['h_eelbrain']
do_sweep = '--sweep' in sys.argv
x, y, h_true = data['x'], data['y'], data['h_true']
i_val, i_test, n_lags, delta = int(data['i_val']), int(data['i_test']), int(data['n_lags']), float(data['delta'])
n_x, n_times = x.shape
n_y = len(y)
p = n_x * n_lags


def lagged(x_segment: np.ndarray) -> np.ndarray:
    "(n_x * n_lags, n) design matrix for one segment; the convolution restarts at the segment start (pad 0), as in Eelbrain"
    n = x_segment.shape[1]
    out = np.zeros((n_x, n_lags, n))
    for lag in range(n_lags):
        out[:, lag, lag:] = x_segment[:, :n - lag]
    return out.reshape(p, n)


segments = {'train': (0, i_val), 'val': (i_val, i_test), 'test': (i_test, n_times)}
X = {key: lagged(x[:, start:stop]) for key, (start, stop) in segments.items()}
Y = {key: y[:, start:stop] for key, (start, stop) in segments.items()}


def sync(device: str):
    if device == 'cuda':
        torch.cuda.synchronize()


def mean_correlation(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([np.corrcoef(a_i.ravel(), b_i.ravel())[0, 1] for a_i, b_i in zip(a, b)]))


def summary(h: np.ndarray, t: float, **extra) -> dict:
    return {
        'time_s': t,
        'test_r': mean_correlation(h.reshape(n_y, -1) @ X['test'], Y['test']),
        'r_h_true': mean_correlation(h, h_true),
        'r_h_eelbrain': mean_correlation(h, h_eelbrain),
        'n_identical_to_eelbrain': int(np.sum(np.all(np.isclose(h, h_eelbrain, atol=1e-6), (1, 2)))),
        'nonzero_fraction': float((np.abs(h) > 1e-12).mean()),
        **extra,
    }


class Stopper:
    "Eelbrain's stopping rule (selective_stopping=0), for all channels at once"

    def __init__(self, h: torch.Tensor):
        self.h_best = h.clone()
        self.best_error = torch.full((n_y,), torch.inf, dtype=h.dtype, device=h.device)
        self.history = []
        self.running = torch.ones(n_y, dtype=torch.bool, device=h.device)

    def check(self, i_step: int, e_test: torch.Tensor, h: torch.Tensor):
        improved = self.running & (e_test < self.best_error)
        self.best_error = torch.where(improved, e_test, self.best_error)
        self.h_best[improved] = h[improved]
        if i_step > 10:
            self.running &= ~(~improved & (e_test > self.history[-1]) & (e_test > self.history[-2]))
        self.history.append(e_test)


def boosting_gpu(dtype: torch.dtype, timing: bool = False) -> tuple[np.ndarray, int, dict]:
    "Eelbrain's algorithm, residual-based, all channels in parallel: every iteration correlates the residual with all lagged predictors"
    device = 'cuda'
    x_train = torch.tensor(X['train'], dtype=dtype, device=device)
    x_val = torch.tensor(X['val'], dtype=dtype, device=device)
    r_train = torch.tensor(Y['train'], dtype=dtype, device=device)
    r_val = torch.tensor(Y['val'], dtype=dtype, device=device)
    s = (x_train ** 2).sum(1)
    h = torch.zeros((n_y, p), dtype=dtype, device=device)
    e_train = (r_train ** 2).sum(1)
    stopper = Stopper(h)
    previous_k = torch.full((n_y,), -1, device=device)
    previous_d = torch.zeros(n_y, dtype=dtype, device=device)
    channels = torch.arange(n_y, device=device)
    parts = {'validation_error': 0., 'correlation_matmul': 0., 'candidate_argmin': 0., 'residual_update': 0., 'stop_check_sync': 0.}
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    for i_step in range(100000):
        if timing:
            events[0].record()
        e_test = (r_val ** 2).sum(1)
        if timing:
            events[1].record()
        stopper.check(i_step, e_test, h)
        t0 = time.perf_counter()
        if not stopper.running.any():  # device -> host synchronization
            break
        t_sync = time.perf_counter() - t0
        if timing:
            events[2].record()
        g = r_train @ x_train.T
        if timing:
            events[3].record()
        e_add = e_train[:, None] - 2 * delta * g + delta ** 2 * s
        e_sub = e_train[:, None] + 2 * delta * g + delta ** 2 * s
        use_sub = e_add > e_sub
        e_min, k = torch.where(use_sub, e_sub, e_add).min(1)
        d = torch.where(use_sub[channels, k], -delta, delta).to(dtype)
        stopper.running &= e_min <= e_train
        stopper.running &= ~((k == previous_k) & (d == -previous_d))
        d = torch.where(stopper.running, d, torch.zeros_like(d))
        if timing:
            events[4].record()
        h[channels, k] += d
        r_train -= d[:, None] * x_train[k]
        r_val -= d[:, None] * x_val[k]
        e_train = torch.where(stopper.running, e_min, e_train)
        previous_k, previous_d = k, d
        if timing:
            events[5].record()
            torch.cuda.synchronize()
            parts['validation_error'] += events[0].elapsed_time(events[1]) / 1000
            parts['stop_check_sync'] += t_sync
            parts['correlation_matmul'] += events[2].elapsed_time(events[3]) / 1000
            parts['candidate_argmin'] += events[3].elapsed_time(events[4]) / 1000
            parts['residual_update'] += events[4].elapsed_time(events[5]) / 1000
    return stopper.h_best.reshape(n_y, n_x, n_lags).cpu().numpy(), i_step, parts


def ridge(device: str, dtype: torch.dtype = torch.float64) -> tuple[np.ndarray, dict, dict]:
    "Closed-form ridge via one eigendecomposition; lambda chosen per channel on the validation segment"
    x_train = torch.tensor(X['train'], dtype=dtype, device=device)
    y_train = torch.tensor(Y['train'], dtype=dtype, device=device)
    x_val = torch.tensor(X['val'], dtype=dtype, device=device)
    y_val = torch.tensor(Y['val'], dtype=dtype, device=device)
    parts = {}
    sync(device)
    t0 = time.perf_counter()
    xtx = x_train @ x_train.T
    xty = x_train @ y_train.T
    sync(device)
    parts['gram'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    eigenvalues, eigenvectors = torch.linalg.eigh(xtx)
    projection = eigenvectors.T @ xty
    sync(device)
    parts['eigh'] = time.perf_counter() - t0
    t0 = time.perf_counter()
    alphas = 10.0 ** np.arange(-2, 7, 0.5)
    lambda_scale = float(eigenvalues.mean()) / 1000
    best_error = torch.full((n_y,), torch.inf, dtype=dtype, device=device)
    h_best = torch.zeros_like(xty)
    i_best = torch.zeros(n_y, dtype=torch.long, device=device)
    for i, alpha in enumerate(alphas):
        h = eigenvectors @ (projection / (eigenvalues + alpha * lambda_scale)[:, None])
        error = ((y_val - h.T @ x_val) ** 2).sum(1)
        better = error < best_error
        best_error = torch.where(better, error, best_error)
        h_best[:, better] = h[:, better]
        i_best[better] = i
    sync(device)
    parts['lambda_search'] = time.perf_counter() - t0
    chosen = alphas[i_best.cpu().numpy()] * lambda_scale
    info = {'condition_number': float(eigenvalues.max() / eigenvalues.min()), 'lambda_median': float(np.median(chosen)), 'lambda_min': float(chosen.min()), 'lambda_max': float(chosen.max())}
    return h_best.T.reshape(n_y, n_x, n_lags).cpu().numpy(), parts, info


def gradient_descent(learning_rate: float, max_epochs: int = 5000, dtype: torch.dtype = torch.float32) -> tuple[np.ndarray, int, float]:
    "Full-batch Adam on the L2 loss (autograd); keeps each channel's best kernel on the validation segment, stops when no channel improved for 50 epochs"
    device = 'cuda'
    x_train = torch.tensor(X['train'], dtype=dtype, device=device)
    y_train = torch.tensor(Y['train'], dtype=dtype, device=device)
    x_val = torch.tensor(X['val'], dtype=dtype, device=device)
    y_val = torch.tensor(Y['val'], dtype=dtype, device=device)
    h = torch.zeros((n_y, p), dtype=dtype, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([h], lr=learning_rate)
    best_error = torch.full((n_y,), torch.inf, dtype=dtype, device=device)
    h_best = torch.zeros_like(h)
    best_epoch = torch.zeros(n_y, dtype=torch.long, device=device)
    patience = 0
    for epoch in range(max_epochs):
        optimizer.zero_grad()
        loss = ((y_train - h @ x_train) ** 2).mean(1).sum()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            error = ((y_val - h @ x_val) ** 2).sum(1)
            better = error < best_error
            best_error = torch.where(better, error, best_error)
            h_best[better] = h[better]
            best_epoch[better] = epoch
            patience = 0 if better.any() else patience + 1
            if patience > 50:
                break
    return h_best.detach().reshape(n_y, n_x, n_lags).cpu().numpy(), epoch + 1, float(best_epoch.float().median())


results = {'n_y': n_y}
boosting_gpu(torch.float32)  # warm-up
for dtype in (torch.float32, torch.float64):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h, n_iterations, _ = boosting_gpu(dtype)
    torch.cuda.synchronize()
    t = time.perf_counter() - t0
    _, _, parts = boosting_gpu(dtype, timing=True)
    results[f'gpu_boosting_{str(dtype)[6:]}'] = summary(h, t, iterations=n_iterations, parts_s=parts)
for device in ('cpu', 'cuda'):
    ridge(device)  # warm-up
    sync(device)
    t0 = time.perf_counter()
    h, parts, info = ridge(device)
    sync(device)
    results[f'ridge_{device}'] = summary(h, time.perf_counter() - t0, parts_s=parts, **info)
learning_rates = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2) if do_sweep else (1e-2,)
for learning_rate in learning_rates:
    gradient_descent(learning_rate, 20)  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    h, n_epochs, best_epoch = gradient_descent(learning_rate)
    torch.cuda.synchronize()
    results[f'adam_lr{learning_rate:g}'] = summary(h, time.perf_counter() - t0, epochs=n_epochs, median_best_epoch=best_epoch)
print(json.dumps(results, indent=1))
