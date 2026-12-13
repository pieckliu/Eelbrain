"""Vectorized held-out evaluation for Eelbrain ``Boosting`` fits

``Boosting.evaluate_fit()`` predicts each target separately with ``convolve_1d()`` and computes the fit metrics
target by target (``Boosting._evaluate()``). :class:`FastEvaluationBoosting` replaces only that step: the prediction
for each test partition is one matrix product (lagged design x averaged kernels) for a chunk of targets, and the
metrics are computed column-wise for the whole chunk. Ranks for ``r_rank`` are computed on several threads.
Everything else (averaging kernels, packaging the :class:`~eelbrain.BoostingResult`) is Eelbrain's code, so
``evaluate_fit()`` returns the same result object, with metrics equal up to floating point rounding
(see ``profile_evaluate_fit.py``).

Supported: scalar targets (no vector dimension), cross-validated evaluation of all test partitions pooled
(``evaluate_fit()`` with the default ``i_test`` and ``partition_results``); other cases fall back to Eelbrain.
"""
from concurrent.futures import ThreadPoolExecutor
import os
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.stats import rankdata

from eelbrain._trf._boosting import Boosting
from eelbrain._trf._fit_metrics import get_evaluators


def rows_for_segments(segments: np.ndarray) -> np.ndarray:
    "Sample indices covered by ``(start, stop)`` segments"
    return np.concatenate([np.arange(start, stop) for start, stop in segments])


def lag_design(
        x: np.ndarray,
        x_pads: np.ndarray,
        segments: np.ndarray,
        n_lags: int,
        i_start: int,
) -> np.ndarray:
    """Lagged design matrix for the samples in ``segments``, matching ``convolve_1d()``

    Columns are predictor-major, then lag; as in ``convolve_1d()``, samples outside the segment that is being
    predicted take the predictor's pad value.

    Parameters
    ----------
    x
        Predictors, ``(n_x, n_times)``.
    x_pads
        Value of each predictor outside the segment.
    segments
        ``(start, stop)`` of the segments to predict.
    n_lags
        Number of lags of the kernel.
    i_start
        Lag of the first kernel sample, in samples.
    """
    n_x = len(x)
    parts = []
    for start, stop in segments:
        rows = np.arange(start, stop)
        design = np.empty((len(rows), n_x, n_lags))
        for i_lag in range(n_lags):
            source = rows - (i_start + i_lag)
            valid = (source >= start) & (source < stop)
            design[:, :, i_lag] = x_pads
            design[valid, :, i_lag] = x[:, source[valid]].T
        parts.append(design.reshape((len(rows), n_x * n_lags)))
    return np.concatenate(parts)


def column_correlation(
        a: np.ndarray,
        b: np.ndarray,
) -> np.ndarray:
    "Pearson correlation of corresponding columns (0 where undefined, as Eelbrain's ``Correlation``)"
    a = a - a.mean(0)
    b = b - b.mean(0)
    with catch_warnings():
        filterwarnings('ignore', "invalid value encountered", RuntimeWarning)
        r = np.einsum('ij,ij->j', a, b) / np.sqrt(np.einsum('ij,ij->j', a, a) * np.einsum('ij,ij->j', b, b))
    r[np.isnan(r)] = 0
    return r


def rank_columns(
        a: np.ndarray,
        workers: int,
) -> np.ndarray:
    "Ranks within each column, in blocks of columns on ``workers`` threads (NumPy sorts release the GIL)"
    if workers == 1 or a.shape[1] == 1:
        return rankdata(a, axis=0)
    out = np.empty(a.shape)

    def rank_block(columns: np.ndarray) -> None:
        out[:, columns] = rankdata(a[:, columns], axis=0)

    with ThreadPoolExecutor(workers) as executor:
        list(executor.map(rank_block, np.array_split(np.arange(a.shape[1]), min(a.shape[1], 4 * workers))))
    return out


class FastEvaluationBoosting(Boosting):
    """``Boosting`` with vectorized prediction and fit metrics in :meth:`evaluate_fit`

    Parameters are those of :class:`eelbrain._trf._boosting.Boosting`; set the chunk size and number of threads
    with the :attr:`chunk_size` and :attr:`rank_workers` attributes.
    """
    chunk_size = 256
    rank_workers = os.cpu_count()

    def _evaluate(
            self,
            metrics,
            hs,
            eval_segments,
            debug=False,
    ):
        if debug or self.data.y.vector_dim or len(eval_segments) != 1:
            return Boosting._evaluate(self, metrics, hs, eval_segments, debug)
        y = self.data.y.flat
        n_y = len(y)
        x = self.data.x.flat
        x_pads = self.data.x.pads
        designs = []
        for h, h_segments in hs:
            designs.append((lag_design(x, x_pads, h_segments, h.shape[-1], self._i_start), rows_for_segments(h_segments), h.reshape((n_y, -1))))
        eval_rows = rows_for_segments(eval_segments[0])
        evaluators, _, _ = get_evaluators(metrics, self.data, eval_segments)
        attrs = {e.attr for e in evaluators}
        y_pred = np.empty((self.data.n_times_flat, self.chunk_size))
        for start in range(0, n_y, self.chunk_size):
            chunk = slice(start, min(start + self.chunk_size, n_y))
            n = chunk.stop - chunk.start
            for design, rows, h in designs:
                y_pred[rows, :n] = design @ h[chunk].T
            observed = y[chunk][:, eval_rows].T
            predicted = y_pred[eval_rows, :n]
            values = {}
            if attrs & {'l1_residual', 'l2_residual'}:
                residual = observed - predicted
                values['l1_residual'] = np.abs(residual).sum(0)
                values['l2_residual'] = np.einsum('ij,ij->j', residual, residual)
            values['l1_total'] = np.abs(observed).sum(0)
            values['l2_total'] = np.einsum('ij,ij->j', observed, observed)
            if 'r' in attrs:
                values['r'] = column_correlation(observed, predicted)
            if 'r_rank' in attrs:
                values['r_rank'] = column_correlation(rank_columns(observed, self.rank_workers), rank_columns(predicted, self.rank_workers))
            for evaluator in evaluators:
                evaluator.xs[0][chunk] = values[evaluator.attr]
        return evaluators
