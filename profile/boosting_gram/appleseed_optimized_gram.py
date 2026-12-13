"""Optimized Gram L2 boosting on all source vertices of Appleseed participants

usage: python appleseed_optimized_gram.py DATASET --speech-models PATH --benchmark PATH [--subjects 01 02 ...] [--models baseline m4-phone ...] [--targets N] [--check-targets N] [--out DIR]

Same workload as ``benchmarks/gram_boosting/scripts/run_meg_benchmark.py --epoch story --m4-layer current-word``
in ramsayxiaoshao/Eelbrain, but with all source vertices, only the optimized Gram solver (V3), and optionally
several participants and models (results in ``OUT/sub-XX/MODEL``; existing results are skipped):

- Data from the ``Appleseed`` pipeline in ramsayxiaoshao/speech-models (``pipeline.py``): ``raw='ica-20'``,
  ``epoch='story'`` (all 11 stories), ``src='ico-4'``, ``inv='fixed-6-MNE-0'``, ``parc='ftp'``, 50 Hz,
  ``filter_x='continuous'``.
- Models (``--models``): the baseline gammatone-8 + gammatone-on-8 + word + phoneme (18 predictors), alone or with
  the magnitude and change of one M4 LSTM layer (phone, current-word or next-word; 20 predictors x 25 lags = 500
  coefficients), 0-500 ms, 50 ms Hamming basis, L2 normalization.
- 4 partitions with test set (12 leaf fits per vertex), ``error='l2'``, ``delta=mindelta=0.005``,
  ``selective_stopping=1``.

The optimized solver is the one from ``benchmarks/gram_boosting/implementations/optimized_gram_boosting.py``.
``fit_shared_partitioned_optimized_gram_boosting()`` computes the design-only Gram matrices for every call; to
keep all vertices in memory budget, this script computes them once per split, as that function does, and then
processes the vertices in chunks (cross products and boosting loop per chunk).
The first ``--check-targets`` vertices are also fit with Eelbrain's Cython ``boosting_fit()`` to verify
equivalence and to time the original solver (first model of each participant only).
Held-out fit metrics are computed with the vectorized ``evaluate_fit()`` from ``fast_evaluation.py``.
"""
import argparse
import csv
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter, strftime, time
from types import SimpleNamespace

import numpy as np
import psutil

M4_TAG = 'lstm-m4-s000-c6a9d15b08449'
STIMULI = ('1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '11b')
BASELINE = 'gammatone-8 + gammatone-on-8 + word + phoneme'
M4_LAYERS = ('phone', 'current-word', 'next-word')
MODELS = {'baseline': BASELINE, **{f'm4-{layer}': f"{BASELINE} + {M4_TAG}-{layer}-magnitude + {M4_TAG}-{layer}-change" for layer in M4_LAYERS}}
SUBJECTS = ('01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12')
EVENT_PREDICTOR_RATE = 100.0  # frame rate used by speech-models to place word/phoneme onsets
DELTA = 0.005
TSTART, TSTOP = 0.0, 0.5


def peak_ram_gb() -> float:
    memory = psutil.Process().memory_info()
    return getattr(memory, 'peak_wset', memory.rss) / 2**30


# 生成 word/phoneme predictor
def stage_event_predictors(dataset: Path) -> None:
    """Create ``{stimulus}~word.pickle`` and ``{stimulus}~phoneme.pickle`` with the speech-models code"""
    from eelbrain import Dataset, Var, load, save
    from evaluation.neural_alignment.data import load_textgrid_alignment
    from evaluation.neural_alignment.eelbrain_pipeline import _stage_event_predictors

    alignments = {stimulus: load_textgrid_alignment(dataset / 'stimuli' / f'{stimulus}.TextGrid', stimulus) for stimulus in STIMULI}
    runtime = SimpleNamespace(Dataset=Dataset, Var=Var, load=load, save=save)
    _stage_event_predictors(dataset / 'derivatives' / 'predictors', alignments, EVENT_PREDICTOR_RATE, runtime)


def gram_statistics(
        candidate_train: np.ndarray,
        update_train: np.ndarray,
        update_validate: np.ndarray,
) -> dict:
    "Design-only statistics, computed exactly as in ``fit_shared_partitioned_optimized_gram_boosting()``"
    statistics = {
        'candidate_diagonal': np.ascontiguousarray(np.einsum("ij,ij->j", candidate_train, candidate_train)),
        'candidate_update_rows': np.ascontiguousarray((candidate_train.T @ update_train).T),
        'update_gram_rows': np.ascontiguousarray((update_train.T @ update_train).T),
    }
    if len(update_validate):
        statistics['validation_gram_rows'] = np.ascontiguousarray((update_validate.T @ update_validate).T)
    else:
        statistics['validation_gram_rows'] = np.empty((0, 0), dtype=np.float64)
    return statistics


def fit_chunk(
        statistics: dict,
        candidate_train: np.ndarray,
        update_train: np.ndarray,
        update_validate: np.ndarray,
        y_train: np.ndarray,
        y_validate: np.ndarray,
        groups: np.ndarray,
) -> tuple[list, float, float]:
    """Cross products and boosting for a chunk of targets, as in ``fit_shared_partitioned_optimized_gram_boosting()``

    Parameters
    ----------
    statistics
        Output of :func:`gram_statistics` for this split.
    candidate_train
        Candidate design for the training rows, ``(n_train, n_coefficients)``.
    update_train
        Update design for the training rows, ``(n_train, n_coefficients)``.
    update_validate
        Update design for the validation rows, ``(n_validate, n_coefficients)``.
    y_train
        Training responses, ``(n_train, n_targets)``.
    y_validate
        Validation responses, ``(n_validate, n_targets)``.
    groups
        Predictor index of each coefficient.
    """
    from benchmarks.gram_boosting.implementations.optimized_gram_boosting import OptimizedGramStatistics, fit_optimized_gram_boosting

    t0 = perf_counter()
    candidate_response_rows = np.ascontiguousarray((candidate_train.T @ y_train).T)
    update_response_rows = np.ascontiguousarray((update_train.T @ y_train).T)
    response_sum_squares = np.einsum("ij,ij->j", y_train, y_train)
    if len(update_validate):
        validation_response_rows = np.ascontiguousarray((update_validate.T @ y_validate).T)
        validation_sum_squares = np.einsum("ij,ij->j", y_validate, y_validate)
    else:
        validation_response_rows = np.empty((y_train.shape[1], 0), dtype=np.float64)
        validation_sum_squares = np.full(y_train.shape[1], np.nan)
    t1 = perf_counter()
    results = []
    for target in range(y_train.shape[1]):
        target_statistics = OptimizedGramStatistics(
            statistics['candidate_diagonal'],
            statistics['candidate_update_rows'],
            statistics['update_gram_rows'],
            candidate_response_rows[target],
            update_response_rows[target],
            float(response_sum_squares[target]),
            statistics['validation_gram_rows'],
            validation_response_rows[target],
            float(validation_sum_squares[target]),
        )
        results.append(fit_optimized_gram_boosting(target_statistics, groups, delta=DELTA, mindelta=DELTA, selective_stopping=1))
    t2 = perf_counter()
    return results, t1 - t0, t2 - t1


def make_evaluator(
        data,
        splits,
        hs: np.ndarray,
        failed: np.ndarray,
        solver_seconds: float,
        fast: bool = True,
):
    """Eelbrain ``Boosting`` object holding externally fitted kernels (as ``_make_evaluator`` in run_meg_benchmark.py)

    With ``fast``, ``evaluate_fit()`` uses the vectorized evaluation from ``fast_evaluation.py``.
    """
    from eelbrain._trf._boosting import Boosting, SplitResult
    from fast_evaluation import FastEvaluationBoosting

    if fast:
        fit = FastEvaluationBoosting(data, splits)
    else:
        fit = Boosting(data, splits)
    fit.tstart = TSTART
    fit.tstart_h = TSTART
    fit.tstop = TSTOP
    fit.selective_stopping = 1
    fit.error = 'l2'
    fit.delta = DELTA
    fit.mindelta = None
    fit._i_start = 0
    fit.hs = hs
    fit.n_workers = 1
    fit.t_fit_done = time()
    fit.t_fit_start = fit.t_fit_done - solver_seconds
    fit.split_results = [SplitResult(index, split, top_split, failed[index].copy()) for index, (top_split, split) in enumerate(splits.leaves)]
    return fit



def load_job(
        experiment,
        subject: str,
        model: str,
        epoch: str,
):
    "TRF job from the Appleseed pipeline (retried once if the pipeline created derivatives, e.g. the scaled MRI, while loading)"
    from eelbrain._experiment.derivative_cache.base import JobInputsChangedError

    kwargs = dict(estimator='boosting', samplingrate=50, filter_x='continuous', subject=subject, epoch=epoch, raw='ica-20', src='ico-4', inv='fixed-6-MNE-0', parc='ftp')
    
    try:
        return experiment.load_trf_job(model, TSTART, TSTOP, **kwargs)
    except JobInputsChangedError as error:
        print(f"Retrying after {error.__class__.__name__}: {error}", flush=True)
        return experiment.load_trf_job(model, TSTART, TSTOP, **kwargs)


def run(
        experiment,
        subject: str,
        out: Path,
        n_targets: int | None,
        check_targets: int,
        chunk_size: int,
        epoch: str,
        model_name: str,
) -> dict:
    """Load the data with the Appleseed pipeline and fit all targets with optimized Gram boosting

    Parameters
    ----------
    experiment
        ``Appleseed`` pipeline.
    subject
        Participant label (without ``sub-``).
    out
        Directory for the results (must not exist).
    n_targets
        Number of source vertices (first ``n_targets``; ``None`` for all).
    check_targets
        Number of vertices to also fit with Eelbrain's Cython solver for comparison.
    chunk_size
        Number of vertices per cross-product/boosting chunk.
    epoch
        Pipeline epoch (``'story'``: all stories; ``'seg1'``: story 1).
    model_name
        Key in :data:`MODELS`.
    """
    import eelbrain
    from eelbrain._trf._boosting import package_splits
    from eelbrain._trf._boosting_opt import boosting_fit
    from eelbrain._trf.shared import DeconvolutionData, lag_window, split_data
    from benchmarks.gram_boosting.implementations import warm_up_numba
    from benchmarks.gram_boosting.implementations.eelbrain_design import lag_design, rows_for_segments

    model = MODELS[model_name]
    timing = {}

    t0 = perf_counter()
    job = load_job(experiment, subject, model, epoch)
    
    
    timing['data_loading'] = perf_counter() - t0
    y = job.y # 源空间的MEG数据
    segments = y if isinstance(y, list) else [y]
    source = segments[0].source
    n_sources = len(source)
    
    if n_targets is None:
        n_targets = n_sources
    elif n_targets < n_sources:
        y = [segment.sub(source=slice(0, n_targets)) for segment in segments] if isinstance(y, list) else y.sub(source=slice(0, n_targets))
        source = source[:n_targets]
    print(f"Loaded {len(segments)} segments, {n_sources} sources; fitting {n_targets}", flush=True)

    t0 = perf_counter()
    
    data = DeconvolutionData(job.xs, y)
    
    data.flatten()
    data.apply_basis(0.05, 'hamming')
    data.normalize('l2')
    
    del job, y, segments
    
    timing['preparation'] = perf_counter() - t0
    
    splits = split_data(data.segments, tstep=data.time.tstep, partitions=4, split='time', scheme='k-fold', validate=None, test=1, min_section=None)
    
    n_xs = [block.n_rows for block in data.x.blocks]  # n_rows是它在扁平矩阵里占的行数（通道数）；baseline 是 18 行，M4 模型是 20 行
    
    # lag 为 0, 20, …, 480 ms，共 25 个；data.time.tstep = 20ms
    _, _, starts_by_predictor, stops_by_predictor = lag_window(TSTART, TSTOP, data.time.tstep, len(n_xs))
    
    i_start_by_x = np.repeat(starts_by_predictor, n_xs).astype(np.int64)
    i_stop_by_x = np.repeat(stops_by_predictor, n_xs).astype(np.int64)
    
    n_lags = int(i_stop_by_x[0] - i_start_by_x[0])
    n_predictors = len(data.x.flat)
    n_coefficients = int(np.sum(i_stop_by_x - i_start_by_x))
    
    if n_coefficients != 25 * n_predictors:
        raise AssertionError(f"expected 25 lags per predictor, found {n_coefficients} coefficients for {n_predictors} predictors")
    
    n_splits = len(splits.leaves)
    timing['numba_warmup_excluded'] = warm_up_numba()

    # Optimized Gram (V3)
    hs = np.empty((n_splits, n_targets, n_predictors, n_lags))
    failed = np.zeros((n_splits, n_targets), bool)
    iterations = np.zeros((n_splits, n_targets), int)
    stopping_reasons = {}
    design_seconds = gram_seconds = cross_seconds = loop_seconds = 0.0
    
    t_start = perf_counter()
    
    for split_index, (_, split) in enumerate(splits.leaves):
        t0 = perf_counter()
        candidate_train, train_rows, groups = lag_design(data.x.flat, data.x.pads, split.train, i_start_by_x, i_stop_by_x)
        update_union, union_rows, _ = lag_design(data.x.flat, data.x.pads, split.train_and_reserved, i_start_by_x, i_stop_by_x)
        union_lookup = {int(row): index for index, row in enumerate(union_rows)}
        update_train = update_union[[union_lookup[int(row)] for row in train_rows]]
        validate_rows = rows_for_segments(split.reserved)
        update_validate = update_union[[union_lookup[int(row)] for row in validate_rows]]
        candidate_train = np.ascontiguousarray(candidate_train)
        update_train = np.ascontiguousarray(update_train)
        update_validate = np.ascontiguousarray(update_validate)
        groups = np.ascontiguousarray(groups, dtype=np.int64)
        t1 = perf_counter()
        statistics = gram_statistics(candidate_train, update_train, update_validate)
        t2 = perf_counter()
        design_seconds += t1 - t0
        gram_seconds += t2 - t1
        for chunk_start in range(0, n_targets, chunk_size):
            chunk = slice(chunk_start, min(chunk_start + chunk_size, n_targets))
            y_chunk = data.y.flat[chunk]
            t0 = perf_counter()
            y_train = np.ascontiguousarray(y_chunk[:, train_rows].T)
            y_validate = np.ascontiguousarray(y_chunk[:, validate_rows].T)
            cross_seconds += perf_counter() - t0
            results, t_cross, t_loop = fit_chunk(statistics, candidate_train, update_train, update_validate, y_train, y_validate, groups)
            cross_seconds += t_cross
            loop_seconds += t_loop
            for target, result in enumerate(results, chunk_start):
                hs[split_index, target] = result.weights.reshape((n_predictors, n_lags))
                failed[split_index, target] = result.failed
                iterations[split_index, target] = len(result.retained_path)
                stopping_reasons[result.stopping_reason] = stopping_reasons.get(result.stopping_reason, 0) + 1
        print(f"split {split_index + 1}/{n_splits} done ({perf_counter() - t_start:.1f} s)", flush=True)
    optimized_seconds = perf_counter() - t_start
    timing.update(optimized_total=optimized_seconds, optimized_design=design_seconds, optimized_gram=gram_seconds, optimized_cross_product=cross_seconds, optimized_boosting_loop=loop_seconds)
    peak_ram_after_fit = peak_ram_gb()

    # Eelbrain's Cython solver on the first vertices
    check = {}
    if check_targets:
        train = package_splits([split.train for _, split in splits.leaves])
        validate = package_splits([split.reserved for _, split in splits.leaves])
        train_and_validate = package_splits([split.train_and_reserved for _, split in splits.leaves])
        hs_original = np.empty((n_splits, check_targets, n_predictors, n_lags))
        failed_original = np.zeros((n_splits, check_targets), bool)
        t0 = perf_counter()
        for split_index in range(n_splits):
            for target in range(check_targets):
                h, steps = boosting_fit(data.y.flat[target], data.x.flat, data.x.pads, train[split_index], validate[split_index], train_and_validate[split_index], i_start_by_x, i_stop_by_x, DELTA, DELTA, 2, 1)
                hs_original[split_index, target] = h
                initial_validation_error = steps[0].e_test
                failed_original[split_index, target] = not any(step.i_step >= 0 and step.e_test < initial_validation_error for step in steps[1:])
        original_seconds = perf_counter() - t0
        ok = ~failed_original
        difference = np.abs(hs[:, :check_targets] - hs_original)[ok]
        check = {
            'n_targets': check_targets,
            'original_solver_seconds': original_seconds,
            'original_seconds_per_target': original_seconds / check_targets,
            'original_extrapolated_all_targets_hours': original_seconds / check_targets * n_targets / 3600,
            'max_abs_weight_difference': float(difference.max()) if difference.size else 0.0,
            'identical_runs': f"{int(np.sum(np.abs(hs[:, :check_targets] - hs_original).max((2, 3)) == 0))}/{hs_original.shape[0] * hs_original.shape[1]}",
            'failed_agreement': bool(np.array_equal(failed[:, :check_targets], failed_original)),
        }
        print(f"check vs. Cython: {check}", flush=True)

    # Fit evaluation (held-out r and L2 proportion explained, as in Eelbrain's boosting())
    t0 = perf_counter()
    result = make_evaluator(data, splits, hs, failed, optimized_seconds).evaluate_fit()
    timing['evaluation'] = perf_counter() - t0
    r = np.asarray(result.r.x)
    proportion_explained = np.asarray(result.proportion_explained.x)
    out.mkdir(parents=True, exist_ok=True)
    eelbrain.save.pickle({'r': result.r, 'r_rank': result.r_rank, 'proportion_explained': result.proportion_explained, 'h': result.h}, out / 'trf_result.pickle')

    hemispheres = np.where(np.arange(n_targets) < source.lh_n, 'lh', 'rh')
    vertices = np.concatenate(source.vertices)
    with (out / 'vertex_results.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['target_index', 'hemisphere', 'vertex', 'r', 'proportion_explained', 'mean_iterations', 'n_failed_runs'])
        for target in range(n_targets):
            writer.writerow([target, hemispheres[target], vertices[target], r[target], proportion_explained[target], iterations[:, target].mean(), int(failed[:, target].sum())])

    summary = {
        'dataset': str(experiment.root),
        'participant': f'sub-{subject}',
        'model_name': model_name,
        'epoch': epoch,
        'model': model,
        'n_time_points': int(data.n_times_flat),
        'n_segments': len(data.segments),
        'n_predictor_channels': n_predictors,
        'n_lags': n_lags,
        'n_coefficients': n_coefficients,
        'n_sources_available': n_sources,
        'n_targets': n_targets,
        'n_solver_runs': n_splits * n_targets,
        'chunk_size': chunk_size,
        'timing_seconds': timing,
        'mean_iterations': float(iterations.mean()),
        'iterations_range': [int(iterations.min()), int(iterations.max())],
        'stopping_reasons': stopping_reasons,
        'n_failed_runs': int(failed.sum()),
        'r': {'mean': float(r.mean()), 'median': float(np.median(r)), 'max': float(r.max()), 'p95': float(np.percentile(r, 95))},
        'r_rank': {'mean': float(np.mean(result.r_rank.x)), 'max': float(np.max(result.r_rank.x))},
        'proportion_explained': {'mean': float(proportion_explained.mean()), 'max': float(proportion_explained.max())},
        'peak_ram_gb_after_fit': peak_ram_after_fit,
        'peak_ram_gb': peak_ram_gb(),
        'check_vs_cython': check,
        'environment': {
            'eelbrain': eelbrain.__version__,
            'python': platform.python_version(),
            'numpy': np.__version__,
            'platform': platform.platform(),
            'logical_cores': os.cpu_count(),
        },
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))  # written last: marks the run as complete
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--speech-models', type=Path, required=True, help="speech-models checkout with pipeline.py (Appleseed)")
    parser.add_argument('--benchmark', type=Path, required=True, help="ramsayxiaoshao/Eelbrain checkout with benchmarks/gram_boosting")
    parser.add_argument('--subjects', nargs='+', default=SUBJECTS, help="participant labels without 'sub-' (default: all)")
    parser.add_argument('--models', nargs='+', choices=tuple(MODELS), default=tuple(MODELS))
    parser.add_argument('--targets', type=int, help="first N source vertices (default: all)")
    parser.add_argument('--check-targets', type=int, default=0, help="vertices to also fit with Eelbrain's Cython solver (first model of each participant)")
    parser.add_argument('--chunk-size', type=int, default=256)
    parser.add_argument('--epoch', choices=('story', 'seg1'), default='story')
    parser.add_argument('--out', type=Path, help="results root (default: results/appleseed_optimized_gram_EPOCH)")
    parser.add_argument('--accept-dataset-ica', action='store_true', help="use the reviewed ICA distributed with the dataset (needed once per participant)")
    args = parser.parse_args()
    
    sys.path.insert(0, str(args.speech_models))
    sys.path.insert(0, str(args.benchmark))
    from pipeline import Appleseed

    if args.out is None:
        args.out = Path(__file__).parent / 'results' / f"appleseed_optimized_gram_{args.epoch}"
    
    # 不读取predictors，生成两类文件：{story}~word.pickle 和 {story}~phoneme.pickle
    stage_event_predictors(args.dataset)
    
    experiment = Appleseed(args.dataset)
    
    for subject in args.subjects: # AppleSeed有12个subjects
        if args.accept_dataset_ica:
            # the dataset ships a reviewed ICA without an Eelbrain cache record
            ica = experiment.load_ica(raw='ica', subject=subject, accept_stale=True)
            print(f"sub-{subject}: using dataset ICA, excluded components: {ica.exclude}", flush=True)
        
        check_targets = args.check_targets
        
        # 逐个遍历：
        # baseline, phoneme-LSTM, current-word LSTM
        for model_name in args.models:
            out = args.out / f'sub-{subject}' / model_name
            if (out / 'summary.json').exists():
                print(f"sub-{subject} {model_name}: done, skipping", flush=True)
                continue
            
            print(f"=== sub-{subject} {model_name} ({strftime('%H:%M:%S')}) ===", flush=True)
            
            summary = run(experiment, subject, out, args.targets, check_targets, args.chunk_size, args.epoch, model_name)
            
            check_targets = 0
            print(json.dumps({key: summary[key] for key in ('participant', 'model_name', 'timing_seconds', 'n_failed_runs', 'r', 'proportion_explained', 'peak_ram_gb')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
