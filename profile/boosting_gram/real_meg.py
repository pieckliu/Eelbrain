"""Eelbrain boosting vs. Gram-matrix boosting on real MEG data (ds007870 Appleseed, story 1)

usage: python real_meg.py DATASET [--subject sub-01] [--sfreq 50] [--targets 1 8 32] [--threads 1 32] [--cache PATH] [--out PATH]

Model: 18 auditory baseline predictors (8-band gammatone envelope and onsets, 1-band envelope and onsets) and the
two M4 current-word predictors (change, magnitude); 0-500 ms lags; Hamming basis 50 ms; error='l2';
12 train/validation splits (no test set); selective_stopping=1.

The inputs to ``eelbrain._trf._boosting_opt.boosting_runs`` are captured from ``Boosting.fit``, so both
implementations receive exactly the same arrays (basis, normalization, splits and padding as in ``boosting()``).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import mne
import numpy as np

from eelbrain import Categorial, NDVar, UTS, load, save
from eelbrain._trf import _boosting
from eelbrain._trf._boosting import Boosting
from eelbrain._trf._boosting_opt import boosting_runs
from eelbrain._trf.shared import DeconvolutionData, split_data
from gram_opt import gram_split_runs, split_grams

STORY = 1
BASELINE = ['gammatone-8', 'gammatone-on-8', 'gammatone-1', 'gammatone-on-1']
M4 = ['lstm-m4-s000-c6a9d15b08449-current-word-change', 'lstm-m4-s000-c6a9d15b08449-current-word-magnitude']
MARGIN = 5  # s of data around the story, for filtering


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    "Pearson correlation without BLAS (numpy's matrix product crashes in some environments)"
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def load_story(
        dataset: Path,
        subject: str,
        sfreq: float,
        l_freq: float = 0.5,
        h_freq: float = 20,
) -> tuple[NDVar, list[NDVar]]:
    """Load MEG data and predictors for story 1

    Parameters
    ----------
    dataset
        Root of the BIDS dataset.
    subject
        Subject folder name.
    sfreq
        Sampling frequency for the analysis.
    l_freq
        High-pass frequency of the MEG band-pass filter.
    h_freq
        Low-pass frequency of the MEG band-pass filter.
    """
    tstep = 1 / sfreq
    predictor_dir = dataset / 'derivatives' / 'predictors'
    xs = []
    for name in BASELINE + M4:
        x = load.unpickle(predictor_dir / f'{STORY}~{name}.pickle')
        if not np.isclose(x.time.tstep, tstep):
            # envelopes are averaged within bins, impulses (M4) summed
            func = 'sum' if name in M4 else 'mean'
            x = x.bin(tstep, dim='time', func=func, label='start')
        x.name = name
        xs.append(x)
    time_dim = xs[0].time
    # MEG
    meg_dir = dataset / subject / 'meg'
    with open(meg_dir / f'{subject}_task-Appleseed_events.tsv') as file:
        events = [row for row in csv.DictReader(file, delimiter='\t') if row['trial_type'] == 'onset']
    onset = float(next(row['onset'] for row in events if int(row['stimulus']) == STORY))
    raw = mne.io.read_raw_fif(meg_dir / f'{subject}_task-Appleseed_split-01_meg.fif', verbose='error')
    raw.pick('mag', exclude='bads')
    raw.crop(onset - MARGIN, onset + time_dim.tstop + MARGIN)
    raw.load_data(verbose='error')
    raw.filter(l_freq, h_freq, verbose='error')
    raw.resample(sfreq, verbose='error')
    i_start = int(round(MARGIN * sfreq))
    data = raw.get_data()[:, i_start:i_start + len(time_dim)]
    y = NDVar(data.T, (time_dim, Categorial('sensor', raw.ch_names)), 'meg')
    return y, xs


def boosting_inputs(
        y: NDVar,
        xs: list[NDVar],
        tstop: float,
        basis: float,
        partitions: int,
        selective_stopping: int,
) -> dict:
    "Arguments that ``boosting()`` passes to ``boosting_runs`` (error='l2', delta=mindelta=0.005, no test set)"
    data = DeconvolutionData(xs, y)
    data.flatten()
    data.apply_basis(basis, 'hamming')
    data.normalize('l2')
    splits = split_data(data.segments, tstep=data.time.tstep, partitions=partitions, test=0)
    fit = Boosting(data, splits)
    captured = {}

    def capture(y, x, x_pads, train, validate, train_and_validate, i_start_by_x, i_stop_by_x, delta, mindelta, error, selective_stopping, num_threads):
        captured.update(y=np.ascontiguousarray(y), x=np.ascontiguousarray(x), x_pads=np.ascontiguousarray(x_pads), train=train, validate=validate, train_and_validate=train_and_validate, i_start_by_x=i_start_by_x, i_stop_by_x=i_stop_by_x, delta=delta, mindelta=mindelta, error=error, selective_stopping=selective_stopping)
        n_times_h = int(np.max(i_stop_by_x) - np.min(i_start_by_x))
        return np.zeros((len(train), len(y), len(x), n_times_h)), np.zeros((len(train), len(y)), bool)

    _boosting.opt.boosting_runs = capture
    try:
        fit.fit(0, tstop, selective_stopping, 'l2')
    finally:
        _boosting.opt.boosting_runs = boosting_runs
    return captured


def compare(
        inputs: dict,
        channels: np.ndarray,
        num_threads: int,
) -> dict:
    """Run both implementations on a subset of channels and compare the kernels

    Parameters
    ----------
    inputs
        Output of :func:`boosting_inputs`.
    channels
        Index of the channels to fit.
    num_threads
        Number of OpenMP threads for both implementations.
    """
    y = np.ascontiguousarray(inputs['y'][channels])
    x, x_pads = inputs['x'], inputs['x_pads']
    lag_start = int(inputs['i_start_by_x'][0])
    n_lags = int(inputs['i_stop_by_x'][0]) - lag_start
    assert np.all(inputs['i_start_by_x'] == lag_start) and np.all(inputs['i_stop_by_x'] == lag_start + n_lags)
    # Eelbrain
    t0 = time.perf_counter()
    hs, failed = boosting_runs(y, x, x_pads, inputs['train'], inputs['validate'], inputs['train_and_validate'], inputs['i_start_by_x'], inputs['i_stop_by_x'], inputs['delta'], inputs['mindelta'], inputs['error'], inputs['selective_stopping'], num_threads)
    t_eelbrain = time.perf_counter() - t0
    # Gram
    t0 = time.perf_counter()
    grams = split_grams(y, x, x_pads, inputs['train'], inputs['validate'], lag_start, n_lags, num_threads)
    t1 = time.perf_counter()
    hs_gram, failed_gram, n_steps = gram_split_runs(*grams, n_lags, inputs['delta'], inputs['mindelta'], inputs['selective_stopping'], num_threads)
    t2 = time.perf_counter()
    # compare
    diff = np.abs(hs - hs_gram).max((2, 3))  # (n_splits, n_y)
    h_mean, h_mean_gram = hs.mean(0), hs_gram.mean(0)
    return {
        'n_targets': len(channels),
        'num_threads': num_threads,
        'n_splits': hs.shape[0],
        'p': x.shape[0] * n_lags,
        'n_train_mean': float(np.mean([np.sum(np.diff(split[split[:, 0] >= 0], axis=1)) for split in inputs['train']])),
        'eelbrain_s': t_eelbrain,
        'gram_setup_s': t1 - t0,
        'gram_boosting_s': t2 - t1,
        'speedup': t_eelbrain / (t2 - t0),
        'steps_mean': float(n_steps.mean()),
        'steps_range': [int(n_steps.min()), int(n_steps.max())],
        'runs_identical': f"{int(np.sum(diff == 0))}/{diff.size}",
        'runs_within_1e-9': f"{int(np.sum(diff < 1e-9))}/{diff.size}",
        'max_abs_diff_in_delta': float(diff.max() / inputs['delta']),
        'failed_equal': bool(np.array_equal(failed, failed_gram > 0)),
        'r_mean_kernel': float(np.mean([correlation(a, b) for a, b in zip(h_mean, h_mean_gram)])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--subject', default='sub-01')
    parser.add_argument('--sfreq', type=float, default=50)
    parser.add_argument('--tstop', type=float, default=0.5)
    parser.add_argument('--basis', type=float, default=0.05)
    parser.add_argument('--partitions', type=int, default=12)
    parser.add_argument('--selective-stopping', type=int, default=1)
    parser.add_argument('--targets', type=int, nargs='+', default=[1, 8, 32])
    parser.add_argument('--threads', type=int, nargs='+', default=[1, 32])
    parser.add_argument('--cache', type=Path, help="pickle file to store/load the preprocessed data")
    parser.add_argument('--out', type=Path, help="JSON file for the results")
    args = parser.parse_args()

    if args.cache and args.cache.exists():
        y, xs = load.unpickle(args.cache)
    else:
        y, xs = load_story(args.dataset, args.subject, args.sfreq)
        if args.cache:
            save.pickle((y, xs), args.cache)
    # nested channel subsets, evenly spaced over the sensor array
    n_max = max(args.targets)
    channels = np.round(np.linspace(0, len(y.sensor) - 1, n_max)).astype(int)
    y = y.sub(sensor=[y.sensor.values[i] for i in channels])
    inputs = boosting_inputs(y, xs, args.tstop, args.basis, args.partitions, args.selective_stopping)
    results = []
    for n_targets in args.targets:
        subset = np.arange(0, n_max, n_max // n_targets)[:n_targets]
        for num_threads in args.threads:
            result = compare(inputs, subset, num_threads)
            result['sfreq'] = args.sfreq
            print(json.dumps(result), flush=True)
            results.append(result)
            if args.out:
                args.out.write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
