# Faster boosting with Gram matrices (prototype)

With `error='l2'`, every boosting step can be computed from precomputed `p × p` Gram matrices,
without scanning the time series. The algorithm is unchanged: the same `2p` candidates, the same choice
of the step with the lowest training error, the same stopping rule and rollback. Only the way the candidate
errors are obtained differs. This folder holds a Cython prototype, benchmarks against
`eelbrain._trf._boosting_opt.boosting_runs`, and PyTorch prototypes of GPU boosting, ridge regression and
gradient descent for comparison. Nothing in the `eelbrain` package is changed.

## Idea

`X` is the lagged design (`p = n_predictors × n_lags` rows), `r` the residual, `g = X r` the correlation of the
residual with every lagged predictor, and `C = X Xᵀ`. The current implementation evaluates every candidate as
`Σ_t (r_t ∓ δ x_k(t))²`, which costs `O(p · n)` per step. Expanding the square gives

```
E±(k) = E ∓ 2δ g_k + δ² C_kk
```

and after applying `h_k += d` the residual changes by `-d X_k`, so

```
g     ← g     - d C[:, k]
g_val ← g_val - d C_val[:, k]
E_val ← E_val - 2d g_val[k] + d² C_val[k, k]
E     ← E±(k)
```

Each step then costs `O(p)` per channel, independent of the length of the data. The setup costs
`O(p² n + n_y p n)` once per split (`C`, `C_val` and the initial `g`, `g_val`).

## Files

| File | Purpose |
| --- | --- |
| `gram_opt.pyx` | Cython prototype: `gram_setup()` (Gram matrices for one segment, no BLAS) and `gram_boosting_runs()` (one run per channel, `prange` over channels) |
| `setup.py` | Builds `gram_opt` in place with the same OpenMP flags as Eelbrain's boosting extension |
| `make_data.py` | Synthetic data: 100 Hz, 10 min, 2 predictors, 0–500 ms kernels (50 lags), train/validate/test = 70/15/15 % |
| `bench.py` | Like-for-like benchmark of Eelbrain boosting and Gram boosting (same compiler, flags, float64, threads) |
| `bench_gpu_ridge_adam.py` | PyTorch prototypes: batched GPU boosting, closed-form ridge, Adam gradient descent |

## Usage

```
python setup.py build_ext --inplace
python make_data.py data_64.npz 64
python bench.py data_64.npz 32 3 h_64.npz
python bench_gpu_ridge_adam.py data_64.npz h_64.npz --sweep  # PyTorch with CUDA
```

The prototype covers a single train/validation split, `error='l2'`, `selective_stopping=0` and
`mindelta=delta`, with `x_pad = 0`.

## Results

Windows laptop with 32 logical CPUs, MSVC 19.44 (`/O2 /openmp`), float64. Eelbrain times are the median of
3 runs (range in parentheses).

| Configuration | Eelbrain | Gram setup | Gram loop | Gram total | Speed-up |
| --- | --- | --- | --- | --- | --- |
| 64 channels, 1 thread | 34.8 s (32.0–35.1) | 0.393 s | 0.0034 s | 0.397 s | 88× |
| 64 channels, 32 threads | 2.42 s (2.36–2.42) | 0.030 s | 0.0038 s | 0.034 s | 71× |
| 1024 channels, 32 threads | 67.9 s (46.2–91.8) | 0.206 s | 0.0053 s | 0.212 s | ~320× (218–434×) |

- Results agree: 969 of 1024 kernels are identical to Eelbrain's (`atol=1e-6`); the rest differ because
  rounding picks a different candidate among near-ties (mean kernel correlation 0.9998, test r 0.3159 for both).
- Single-threaded, a step costs 0.33 µs per channel with Gram matrices and 3.4 ms in Eelbrain.
- Almost all remaining time is the setup, implemented as plain loops; BLAS or FFT would speed it up further.
- Eelbrain timings at 1024 channels varied between 31 and 92 s across runs on this machine.

Other approaches, 1024 channels (PyTorch 2.9, RTX 5070 Laptop GPU):

| Method | Time | Test r | r(h, true kernel) | Non-zero weights |
| --- | --- | --- | --- | --- |
| Eelbrain boosting (32 threads) | 67.9 s | 0.3159 | 0.864 | 28 % |
| Batched GPU boosting, float32 | 1.57 s | 0.3159 | 0.864 | 28 % |
| Batched GPU boosting, float64 | 11.9 s | 0.3159 | 0.864 | 28 % |
| Ridge, closed form, λ per channel (CPU) | 0.30 s | 0.3183 | 0.931 | 100 % |
| Adam gradient descent, lr = 0.01 (GPU) | 45.7 s | 0.3178 | 0.861 | 100 % |

- float32 on the GPU changes the search path for 14 % of the channels; consumer GPUs are slow in float64.
- Adam depends strongly on the learning rate (r(h, true) from 0.735 to 0.912 at 64 channels) and keeps
  running until the slowest channel stops.
- The true kernels in the synthetic data are smooth, which favors ridge; boosting was run without `basis`.
  Kernel quality needs to be compared on real data.

## Open points

- The Gram form only applies to `error='l2'`; the pipeline `Boosting` estimator defaults to `error='l1'`.
- `C` needs to follow Eelbrain's segment rules (convolution restarts at each segment, `x_pad` outside it);
  for cross-validation, per-partition Gram matrices can be summed.
- `selective_stopping` and delta halving fit the same scheme (undo = `g += d C[:, k]`).
- For very large `p` (e.g. 12 800 lagged predictors) `C` needs ~1.3 GB in float64.
- Results are not bitwise identical to the current implementation, so a new result version would be needed.
