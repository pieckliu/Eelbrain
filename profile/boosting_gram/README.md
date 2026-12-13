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
| `gram_opt.pyx` | Cython prototype. Single split: `gram_setup()`, `gram_boosting_runs()`. Same arguments as `boosting_runs()` (several splits, `x_pads`, selective stopping, delta halving): `split_grams()`, `gram_split_runs()`. No BLAS |
| `setup.py` | Builds `gram_opt` in place with the same OpenMP flags as Eelbrain's boosting extension |
| `make_data.py` | Synthetic data: 100 Hz, 10 min, 2 predictors, 0–500 ms kernels (50 lags), train/validate/test = 70/15/15 % |
| `bench.py` | Like-for-like benchmark of Eelbrain boosting and Gram boosting (same compiler, flags, float64, threads) |
| `bench_gpu_ridge_adam.py` | PyTorch prototypes: batched GPU boosting, closed-form ridge, Adam gradient descent |
| `real_meg.py` | Real MEG data (ds007870): captures the inputs `Boosting.fit()` passes to `boosting_runs()` and runs both implementations on them |
| `appleseed_optimized_gram.py` | Optimized Gram solver from ramsayxiaoshao/Eelbrain on all source vertices (Appleseed pipeline), for several participants and models |
| `fast_evaluation.py` | `FastEvaluationBoosting`: `Boosting` with a vectorized `evaluate_fit()` (same results, ~17× faster here) |
| `plot_appleseed_result.py` | Source-space maps of held-out r and proportion explained |
| `compare_appleseed_models.py` | Vertex-wise comparison of two fits (baseline + M4 vs. baseline) with difference maps |
| `group_appleseed_models.py` | Group comparison of the M4 models with the baseline (TFCE on fsaverage, maps) |
| `profile_evaluate_fit.py` | Profile of `Boosting.evaluate_fit()` and a vectorized alternative |

## Usage

```
python setup.py build_ext --inplace
python make_data.py data_64.npz 64
python bench.py data_64.npz 32 3 h_64.npz
python bench_gpu_ridge_adam.py data_64.npz h_64.npz --sweep  # PyTorch with CUDA
python real_meg.py C:/code/0dataset/ds007870 --targets 1 8 32 --threads 1 32 --cache sub-01_50Hz.pickle
```

`gram_setup()` / `gram_boosting_runs()` cover a single train/validation split with `selective_stopping=0`,
`mindelta=delta` and `x_pad = 0`. `split_grams()` / `gram_split_runs()` take the same arguments as
`boosting_runs()` (`error='l2'` only).

### Segments and padding

Eelbrain restarts the convolution at every training and validation segment and pads `x` with `x_pads`, so
the lagged design matrix depends on the split. `split_grams()` cuts the data at all segment boundaries,
computes the Gram matrices of each piece once (implicit lags: dot products of shifted, padded copies of `x`;
no lagged design matrix), and adds, for each boundary inside a segment, a correction from the
`n_lags - 1` rows next to it, where the merged segment sees data instead of padding. A split's training matrices
are the total minus what the split leaves out.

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

## Real MEG data

`real_meg.py`, ds007870 sub-01, story 1 (224.6 s), 157 magnetometers minus 7 bad channels, band-pass
0.5–20 Hz, resampled to 50 Hz. Predictors: 18 baseline (gammatone 8 bands + onsets 8 bands + 1-band envelope +
1-band onsets) and 2 M4 current-word predictors (change, magnitude); lags 0–500 ms in 20 ms steps (25 lags,
`p = 500`); Hamming basis 50 ms; `error='l2'`, `delta=mindelta=0.005`; 12 train/validation splits without
test set (10 294 training samples per split on average); `selective_stopping=1`. Targets are evenly spaced
sensors (nested subsets). Both implementations get the arrays `Boosting.fit()` passes to `boosting_runs()`.
Single runs on the same machine.

| Targets | Threads | Eelbrain | Gram setup | Gram boosting | Gram total | Speed-up | Identical runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 1.95 s | 0.969 s | 0.002 s | 0.971 s | 2.0× | 12/12 |
| 1 | 32 | 0.329 s | 0.170 s | 0.006 s | 0.175 s | 1.9× | 12/12 |
| 8 | 1 | 10.8 s | 1.003 s | 0.011 s | 1.015 s | 10.6× | 96/96 |
| 8 | 32 | 0.857 s | 0.169 s | 0.007 s | 0.175 s | 4.9× | 96/96 |
| 32 | 1 | 37.4 s | 1.081 s | 0.043 s | 1.124 s | 33× | 384/384 |
| 32 | 32 | 2.87 s | 0.198 s | 0.008 s | 0.207 s | 14× | 384/384 |
| 150 (all good sensors) | 1 | 175.4 s | 1.550 s | 0.210 s | 1.760 s | 100× | 1800/1800 |
| 150 (all good sensors) | 32 | 11.85 s | 0.273 s | 0.017 s | 0.291 s | 41× | 1800/1800 |

- All kernels are bitwise identical to Eelbrain's (maximum difference 0), including the failed flags.
- Runs on MEG data are short (42–58 steps on average, 22–113), so the Gram setup, which does not depend on the
  number of steps, is 96–100 % of the Gram time. A step costs ~2.3 ms in Eelbrain and ~2.7 µs with
  Gram matrices (single thread).
- The Gram matrix `C` is shared by all channels; each channel only adds its cross-products `g` (~5.3 ms
  single-threaded, ~0.8 ms with 32 threads). The speed-up therefore grows with the number of targets but levels
  off, at roughly 220× (1 thread) and 100× (32 threads) on this data, extrapolated from the runs above.
- With 1 target only 12 runs exist, so Eelbrain uses at most 12 threads.

### 100 Hz

Same model at 100 Hz (`--sfreq 100 --tstop 0.25`): 25 lags now span 0–240 ms (`p = 500`), Hamming basis
5 samples, 20 588 training samples per split on average.

| Targets | Threads | Eelbrain | Gram setup | Gram boosting | Gram total | Speed-up | Identical runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 3.58 s | 1.853 s | 0.002 s | 1.856 s | 1.9× | 12/12 |
| 1 | 32 | 0.554 s | 0.270 s | 0.006 s | 0.276 s | 2.0× | 12/12 |
| 8 | 1 | 21.0 s | 1.791 s | 0.007 s | 1.798 s | 11.7× | 96/96 |
| 8 | 32 | 1.37 s | 0.220 s | 0.006 s | 0.226 s | 6.1× | 96/96 |
| 32 | 1 | 104.8 s | 2.137 s | 0.044 s | 2.182 s | 48× | 384/384 |
| 32 | 32 | 5.68 s | 0.284 s | 0.008 s | 0.291 s | 19.5× | 384/384 |

- Twice the data doubles both Eelbrain's step cost and the Gram setup; the Gram boosting loop does not depend on
  the length of the data. Step counts are similar to 50 Hz (42–58 on average).

### Source space, all vertices (optimized Gram from ramsayxiaoshao/Eelbrain)

`appleseed_optimized_gram.py` runs the "Optimized Gram L2" solver (V3) of
`ramsayxiaoshao/Eelbrain/benchmarks/gram_boosting` on the workload of its `run_meg_benchmark.py --epoch story
--m4-layer current-word`, with all source vertices instead of the first 1/8/32. Data come from the `Appleseed`
pipeline in `ramsayxiaoshao/speech-models` (branch `codex/acoustic-word-lstm`, `pipeline.py`): sub-01, all 11
stories, `raw='ica-20'` (tSSS → 1–40 Hz → ICA → 20 Hz), `src='ico-4'`, `inv='fixed-6-MNE-0'`, `parc='ftp'`
(3801 vertices), 50 Hz. Model: gammatone-8 + gammatone-on-8 + word + phoneme + M4 current-word magnitude/change
(20 × 25 = 500 coefficients), 4 partitions with test set (12 fits per vertex), `error='l2'`,
`delta=mindelta=0.005`, `selective_stopping=1`. The design-only Gram matrices are computed once per split; the
vertices are processed in chunks of 256 for the cross products and the boosting loop.

```
python appleseed_optimized_gram.py C:/code/0dataset/ds007870 --speech-models C:/code/speech-models --benchmark C:/code/ramsay-eelbrain --subjects 01 --models m4-current-word --check-targets 32 --accept-dataset-ica
```

Setup on a fresh copy of ds007870: the script creates the `word`/`phoneme` predictor files with the speech-models
code, Eelbrain downloads `fsaverage` and scales it for each participant, and `--accept-dataset-ica` registers the
reviewed ICA in `derivatives/mne` (needed once per participant). Eelbrain reads the scaling parameters from
`derivatives/freesurfer/sub-XX/MRI scaling parameters.cfg` and refuses to create the scaled MRI if the folder holds
anything else: the dataset ships `MRI_scaling_parameters.cfg` for sub-02–12, which has to be renamed. When the MRI is
created while loading, the pipeline raises `JobInputsChangedError`; the script then loads again.

The results in this section were computed before `fast_evaluation.py`, with Eelbrain's `evaluate_fit()`.

Results (140 756 time points, 3801 vertices, 45 612 boosting runs, one process, NumPy/OpenBLAS with default threading on 32 logical CPUs):

| Step | Time |
| --- | --- |
| Lagged design (12 splits) | 21.1 s |
| Gram matrices (once per split) | 2.5 s |
| Cross products (incl. copying `y`) | 41.2 s |
| Boosting loop | 21.1 s |
| **Optimized Gram total** | **86.3 s** |
| Eelbrain Cython `boosting_fit`, single thread, first 32 vertices | 283.6 s (8.86 s per vertex) |
| Same, extrapolated to 3801 vertices | ~9.4 h |
| `Boosting.evaluate_fit()` (TRF averaging, prediction, r) | 710.7 s |

- First 32 vertices against Cython: maximum weight difference 1.7e-18, failed runs identical (376/384 runs
  bitwise identical); same numbers as reported for 32 targets in ramsayxiaoshao/Eelbrain.
- 24.2 steps per run on average (1–155); 161 of 45 612 runs failed validation (127 vertices, none in all 12 runs).
- Held-out r: mean 0.043, median 0.029, 95th percentile 0.127, max 0.227 (right hemisphere: mean 0.052; left: 0.034).
- Peak memory 9.2 GB (the source-space response alone is 4.3 GB).
- With the solver at 86 s, the Python evaluation of the fit (`evaluate_fit`) is now the slowest step.

`plot_appleseed_result.py` maps r and the proportion explained on the inflated surface (MNE/PyVista; the
mayavi/PySurfer screenshots of `eelbrain.plot.brain` come out empty in this environment).

#### M4 current-word vs. baseline

`--models baseline` fits the 18 baseline predictors alone (450 coefficients; solver 79.3 s, evaluation 705.6 s).
`compare_appleseed_models.py` compares the two held-out fits vertex by vertex (full minus baseline):

| | All 3801 vertices | 381 vertices with the best baseline fit (top 10 %) |
| --- | --- | --- |
| Δ r, mean (max) | 0.0043 (0.025) | 0.0085 (0.025) |
| Δ proportion explained, mean (max) | 0.00051 (0.0066) | 0.0023 (0.0066) |
| Vertices with Δ proportion explained > 0 | 3121 (82 %) | 381 (100 %) |
| Relative increase in variance explained | | 13 % |

The increase is largest around the superior temporal gyrus in both hemispheres. This is a single participant without
a statistical test; the Pipeline tests model comparisons across participants.

#### Why `evaluate_fit()` takes 12 minutes

`profile_evaluate_fit.py` profiles `evaluate_fit()` on 256 vertices of the same data (48.5 s; ×14.85 = 719 s for
3801 vertices, matching the 710 s measured):

| Part of `evaluate_fit()` | 256 vertices | Share |
| --- | --- | --- |
| Prediction: `convolve_1d()` per vertex and test partition (single thread) | 34.3 s | 71 % |
| `r_rank`: `scipy.stats.spearmanr()` per vertex (two `argsort` of 140 756 samples) | 12.6 s | 26 % |
| `r`, `l1`/`l2` residual and total | ~0.6 s | 1 % |

- `_evaluate()` loops over the vertices in Python. For each vertex, `convolve_1d()` computes
  20 × 25 × 140 756 ≈ 70 M multiply-adds with a scalar loop (innermost loop over predictors, a bounds check in the
  innermost loop, scattered writes to `out`): ~0.5 GFLOP/s, one core.
- The prediction is a matrix product: for each test partition, lagged design (`n_test × 500`) × averaged kernels
  (`500 × n_vertices`). With BLAS this takes 0.17 s for 256 vertices instead of 34.3 s (~200×).
- Ranks: `spearmanr()` is single threaded. NumPy's sort releases the GIL, so ranking blocks of columns on
  32 threads takes 1.7 s instead of 12.6–13.1 s.

Vectorized evaluation (`evaluate_vectorized()` in `profile_evaluate_fit.py`: one matrix product per test partition,
metrics for a chunk of vertices at once), 256 vertices, same results as `evaluate_fit()` (maximum difference 4.6e-16
for r, 4.4e-16 for proportion explained, 3.5e-18 for r_rank):

| Variant | 256 vertices | 3801 vertices (extrapolated) |
| --- | --- | --- |
| `evaluate_fit()` | 48.5 s | 719 s |
| Vectorized, ranks on 32 threads | 2.7 s + 1.3 s design | ~42 s |
| Vectorized, without `r_rank` | 1.0 s + 1.3 s design | ~16 s |

Options for Eelbrain, in order of effect:

1. Predict blocks of `y` with a matrix product (or parallelize `convolve_1d()` over `y` with `prange`, as
   `convolve_2d()` already does), and compute the metrics for the block with array operations.
2. Compute `r_rank` with ranks over a block of columns on several threads, or only on request (it is rarely used,
   and is a quarter of the time).
3. Fix the loop order in `convolve_segment()` (time innermost, no branch in the innermost loop) so the compiler can
   vectorize it; this helps every caller of `convolve_1d()` but alone does not remove the per-vertex Python loop.

The lagged design for the test partitions costs 1.3 s here (Python `lag_design()`); with many vertices it is
amortized, and the boosting fit already builds the same rows.

`fast_evaluation.py` implements option 1 and 2 without changing Eelbrain: `FastEvaluationBoosting` overrides only
`Boosting._evaluate()` (scalar targets, all test partitions pooled; other cases use Eelbrain's code), so
`evaluate_fit()` returns the same `BoostingResult`. Checks:

- Synthetic data (3 segments, 37 targets, `tstart=-0.05` without basis and `tstart=0` with a 50 ms basis): maximum
  difference to `Boosting.evaluate_fit()` 9e-16 for r, 6e-17 for r_rank, 1e-16 for proportion explained, identical h.
- sub-01, all 3801 vertices, rerun of the baseline and M4 current-word fits above: identical kernels, maximum
  difference 7e-15 for r and 4e-16 for proportion explained; 40 s instead of 706–711 s.

### All participants: M4 layers vs. baseline

All 12 participants, all stories, 3801 vertices, four models: the baseline (18 predictors) and the baseline plus the
magnitude and change of one M4 LSTM layer (`phone`, `current-word` or `next-word`; 20 predictors). Same settings as
above; fit metrics with `fast_evaluation.py`.

```
python appleseed_optimized_gram.py C:/code/0dataset/ds007870 --speech-models C:/code/speech-models --benchmark C:/code/ramsay-eelbrain --check-targets 4 --accept-dataset-ica
python group_appleseed_models.py results/appleseed_optimized_gram_story
```

Timing (one process, 32 logical CPUs; 4 h 15 min in total, including one restart):

| Step | Time |
| --- | --- |
| First load of a participant (tSSS, ICA, filters, forward model and inverse operator; cached afterwards) | 10–14 min |
| Load from the cache (source estimate from cached raw data and inverse operator) | ~9 s |
| Optimized Gram fit, per model | 76–91 s |
| `evaluate_fit()` (`fast_evaluation.py`), per model | 39–41 s |

Three runs took 1.5–3× longer while the machine was busy (sub-09 phone and current-word, sub-11 next-word). The
first 4 vertices of each participant's baseline fit agree with Eelbrain's Cython solver (maximum weight difference
≤ 1.7e-18, failed runs identical). sub-02 fits worst (mean r 0.025, 11 % of runs failed validation).

`group_appleseed_models.py` morphs each participant's maps to fsaverage (a relabeling, as the MRIs are scaled
fsaverage) and compares each M4 model with the baseline: vertex-wise one-tailed related t-test of the held-out
proportion explained with TFCE, all 4095 sign-flip permutations, corrected over the 3801 vertices; and a one-tailed
related t-test of the improvement averaged over vertices (n = 12, df = 11):

| Model | Proportion explained, mean | r, mean | Δ proportion explained, mean (max of group mean) | Relative to baseline | Averaged improvement | TFCE: vertices p < .05 (lh / rh) | max t |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.00289 | 0.0378 | | | | | |
| + M4 phone | 0.00305 | 0.0390 | 0.00016 (0.0021) | +5.7 % | t = 6.78, p = 1.5e-5, 12/12 | 1531 (656 / 875), p < .001 | 7.6 |
| + M4 current-word | 0.00334 | 0.0411 | 0.00045 (0.0047) | +15.6 % | t = 8.83, p = 1.3e-6, 12/12 | 2429 (1145 / 1284), p < .001 | 11.1 |
| + M4 next-word | 0.00294 | 0.0381 | 0.00005 (0.0009) | +1.7 % | t = 3.41, p = .003, 11/12 | 172 (124 / 48), p = .0005 | 6.8 |

The layers differ from each other (improvement averaged over vertices, two-tailed related t-tests):
current-word > phone (t = 7.86, p = 7.7e-6), phone > next-word (t = 5.76, p = 1.3e-4), current-word > next-word
(t = 9.80, p = 9.0e-7).

- The baseline explains most variance around the superior temporal gyrus and auditory cortex, more on the right.
- The improvements are largest in the same area, bilaterally. With MNE's spatial spread, the significant vertices
  extend over most of the lateral cortex in the `ftp` parcellation (temporal, supramarginal, pre- and postcentral);
  the peaks of the maps, not the extent of the significant area, show where the effect is.
- next-word adds little, mostly on the left (superior temporal, postcentral, supramarginal).
- The fit metrics are cross-validated (held-out test partitions), so adding predictors does not inflate them.

Maps in `results/appleseed_optimized_gram_story/group/`: `MODEL_proportion_explained.png` (common color scale),
`MODEL_delta_proportion_explained.png` (common color scale), `MODEL_tfce_t_p05.png`, and
`delta_by_participant.png`; numbers in `group.json` and `participants.csv`.

## Open points

- The setup dominates on real data. The piece Gram matrices are computed as plain dot products
  (`O(p² n)`); using their Toeplitz structure (`C[(i, l+1), (j, m+1)] = C[(i, l), (j, m)]` plus edge terms)
  would reduce this to `O(n_x² n_lags n)`, about 25× fewer operations here.

- The Gram form only applies to `error='l2'`; the pipeline `Boosting` estimator defaults to `error='l1'`.
- For very large `p` (e.g. 12 800 lagged predictors) `C` needs ~1.3 GB in float64.
- On the synthetic data, ~5 % of kernels differ from the current implementation (near-ties resolved differently by
  rounding); on the real MEG data all were identical. A new result version may still be needed.
