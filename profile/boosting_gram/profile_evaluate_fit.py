"""Profile ``Boosting.evaluate_fit()`` on the Appleseed source-space workload and test a vectorized alternative

usage: python profile_evaluate_fit.py DATASET --speech-models PATH --benchmark PATH [--targets N]

Uses the data of ``appleseed_optimized_gram.py`` (sub-01, all stories, baseline + M4 current-word) for the first
``--targets`` vertices. The kernels are random: the cost of the evaluation does not depend on their values.

1. ``cProfile`` of ``evaluate_fit()`` with the default metrics.
2. ``evaluate_fit(metrics=...)`` for subsets of the metrics, to attribute the time to prediction and metrics.
3. A vectorized evaluation (prediction as one matrix product per test partition, metrics on all targets at once),
   compared to ``evaluate_fit()``. This is the prototype of ``fast_evaluation.FastEvaluationBoosting``, which the
   experiments use.
"""
import argparse
import cProfile
import io
import json
import os
import pstats
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from fast_evaluation import column_correlation, rank_columns


def evaluate_vectorized(
        fit,
        designs: list,
        chunk_size: int,
        rank: bool,
        rank_workers: int = 1,
) -> tuple[dict, dict]:
    """Held-out prediction and fit metrics for all targets, chunked over targets

    Parameters
    ----------
    fit
        Eelbrain ``Boosting`` object with ``hs`` and ``split_results``.
    designs
        ``(design, rows)`` for each test partition, from ``lag_design(x, x_pads, split.reserved, ...)``.
    chunk_size
        Number of targets per chunk.
    rank
        Compute the Spearman rank correlation.
    rank_workers
        Threads for computing ranks.
    """
    timing = {'average_h': 0.0, 'predict': 0.0, 'metrics': 0.0, 'rank': 0.0}
    y = fit.data.y.flat
    n_y = len(y)
    t0 = perf_counter()
    partitions = [[result for result in fit.split_results if result.top_split is split] for split in fit.splits.splits]
    hs = [fit._get_h(partition).reshape((n_y, -1)) for partition in partitions]
    timing['average_h'] += perf_counter() - t0
    eval_rows = np.sort(np.concatenate([rows for _, rows in designs]))
    out = {key: np.empty(n_y) for key in ('r', 'r_rank', 'l1_residual', 'l2_residual', 'l1_total', 'l2_total')}
    y_pred = np.empty((fit.data.n_times_flat, chunk_size))
    for start in range(0, n_y, chunk_size):
        chunk = slice(start, min(start + chunk_size, n_y))
        n = chunk.stop - chunk.start
        t0 = perf_counter()
        for (design, rows), h in zip(designs, hs):
            y_pred[rows, :n] = design @ h[chunk].T
        t1 = perf_counter()
        observed = y[chunk][:, eval_rows].T
        predicted = y_pred[eval_rows, :n]
        residual = observed - predicted
        out['r'][chunk] = column_correlation(observed, predicted)
        out['l1_residual'][chunk] = np.abs(residual).sum(0)
        out['l2_residual'][chunk] = np.einsum('ij,ij->j', residual, residual)
        out['l1_total'][chunk] = np.abs(observed).sum(0)
        out['l2_total'][chunk] = np.einsum('ij,ij->j', observed, observed)
        t2 = perf_counter()
        if rank:
            out['r_rank'][chunk] = column_correlation(rank_columns(observed, rank_workers), rank_columns(predicted, rank_workers))
        t3 = perf_counter()
        timing['predict'] += t1 - t0
        timing['metrics'] += t2 - t1
        timing['rank'] += t3 - t2
    out['proportion_explained'] = 1 - out['l2_residual'] / out['l2_total']
    return out, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--speech-models', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, required=True)
    parser.add_argument('--targets', type=int, default=256)
    parser.add_argument('--chunk-size', type=int, default=256)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.speech_models))
    sys.path.insert(0, str(args.benchmark))
    from eelbrain._trf.shared import DeconvolutionData, lag_window, split_data
    from pipeline import Appleseed
    from benchmarks.gram_boosting.implementations.eelbrain_design import lag_design
    from appleseed_optimized_gram import MODELS, TSTART, TSTOP, make_evaluator

    experiment = Appleseed(args.dataset, subject='01')
    job = experiment.load_trf_job(MODELS['m4-current-word'], TSTART, TSTOP, estimator='boosting', samplingrate=50, filter_x='continuous', subject='01', epoch='story', raw='ica-20', src='ico-4', inv='fixed-6-MNE-0', parc='ftp')
    y = [segment.sub(source=slice(0, args.targets)) for segment in job.y]
    data = DeconvolutionData(job.xs, y)
    data.flatten()
    data.apply_basis(0.05, 'hamming')
    data.normalize('l2')
    del job, y
    splits = split_data(data.segments, tstep=data.time.tstep, partitions=4, split='time', scheme='k-fold', validate=None, test=1, min_section=None)
    n_xs = [block.n_rows for block in data.x.blocks]
    _, _, starts_by_predictor, stops_by_predictor = lag_window(TSTART, TSTOP, data.time.tstep, len(n_xs))
    i_start_by_x = np.repeat(starts_by_predictor, n_xs).astype(np.int64)
    i_stop_by_x = np.repeat(stops_by_predictor, n_xs).astype(np.int64)
    n_lags = int(i_stop_by_x[0] - i_start_by_x[0])
    n_x = len(data.x.flat)
    rng = np.random.default_rng(0)
    hs = rng.normal(0, 0.01, (len(splits.leaves), args.targets, n_x, n_lags))
    failed = np.zeros((len(splits.leaves), args.targets), bool)
    fit = make_evaluator(data, splits, hs, failed, 0, fast=False)
    report = {'n_targets': args.targets, 'n_times': int(data.n_times_flat), 'n_coefficients': n_x * n_lags}

    # 1. cProfile of the default evaluation
    profiler = cProfile.Profile()
    t0 = perf_counter()
    profiler.enable()
    reference = fit.evaluate_fit()
    profiler.disable()
    report['evaluate_fit_seconds'] = perf_counter() - t0
    stream = io.StringIO()
    pstats.Stats(profiler, stream=stream).sort_stats('tottime').print_stats(15)
    print(stream.getvalue())

    # 2. evaluate_fit() with subsets of metrics
    report['evaluate_fit_by_metrics_seconds'] = {}
    # prediction only (what evaluate_fit(metrics=(), debug=True) does, without packaging y_pred for ragged data)
    t0 = perf_counter()
    partitions = [[result for result in fit.split_results if result.top_split is split] for split in splits.splits]
    fit._evaluate((), [(fit._get_h(partition), split.reserved) for partition, split in zip(partitions, splits.splits)], [], True)
    report['evaluate_fit_by_metrics_seconds']['prediction only'] = perf_counter() - t0
    for metrics in [('r',), ('r_rank',), ('l1_residual', 'l2_residual', 'l1_total', 'l2_total')]:
        t0 = perf_counter()
        fit.evaluate_fit(metrics=metrics)
        report['evaluate_fit_by_metrics_seconds'][' + '.join(metrics) or 'prediction only'] = perf_counter() - t0

    # 3. vectorized
    t0 = perf_counter()
    designs = [lag_design(data.x.flat, data.x.pads, split.reserved, i_start_by_x, i_stop_by_x)[:2] for split in splits.splits]
    designs = [(np.ascontiguousarray(design), rows) for design, rows in designs]
    report['vectorized_design_seconds'] = perf_counter() - t0
    report['vectorized'] = {}
    for name, rank, workers in (('without rank', False, 1), ('with rank', True, 1), (f'with rank, {os.cpu_count()} threads', True, os.cpu_count())):
        t0 = perf_counter()
        vectorized, timing = evaluate_vectorized(fit, designs, args.chunk_size, rank, workers)
        report['vectorized'][name] = {'seconds': perf_counter() - t0, 'breakdown': timing}
    report['max_abs_difference'] = {key: float(np.max(np.abs(vectorized[key] - np.asarray(getattr(reference, key).x)))) for key in ('r', 'r_rank', 'proportion_explained')}
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
