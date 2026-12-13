# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
"""Gram-matrix boosting (L2), same structure as eelbrain._trf._boosting_opt.boosting_runs

One run per channel, parallelized with prange over channels; same candidate set, stopping rule and rollback
(selective_stopping=0, mindelta=delta). The only difference is how the candidate errors are obtained:
from the recursively updated correlation g = X r (O(p) per step) instead of scanning the residual (O(p * n) per step).
"""
cimport cython
from cython.parallel import parallel, prange
from libc.stdlib cimport malloc, free
import numpy as np

cimport numpy as np

ctypedef np.float64_t FLOAT64
ctypedef np.int64_t INT64

cdef double inf = float('inf')
cdef Py_ssize_t MAX_STEPS = 100000


def gram_setup(
        FLOAT64[:, ::1] y,  # (n_y, n_times)
        FLOAT64[:, ::1] x,  # (n_x, n_times)
        Py_ssize_t seg_start,
        Py_ssize_t seg_stop,
        Py_ssize_t n_lags,
        int num_threads,
):
    """Gram matrices for one data segment, computed in Cython (no BLAS), without building the lagged design matrix

    Lagged predictor (j, tau) at time t is x[j, t - tau] for t >= seg_start + tau, and 0 (pad) before that,
    i.e., the convolution restarts at the segment start, as in Eelbrain (here with x_pad = 0).

    Returns
    -------
    c : (p, p) lagged predictor cross-products
    g : (n_y, p) correlation of y with each lagged predictor
    e : (n_y,) sum of squares of y
    """
    cdef:
        Py_ssize_t n_y = y.shape[0]
        Py_ssize_t n_x = x.shape[0]
        Py_ssize_t p = n_x * n_lags
        FLOAT64[:, ::1] c = np.zeros((p, p))
        FLOAT64[:, ::1] g = np.zeros((n_y, p))
        FLOAT64[::1] e = np.zeros(n_y)
        Py_ssize_t a, b, ja, jb, ta, tb, t, t0, i_y, j, tau
        double acc

    with nogil, parallel(num_threads=num_threads):
        # C[a, b] for a <= b; overlap starts after the larger lag
        for a in prange(p, schedule='guided'):
            ja = a // n_lags
            ta = a % n_lags
            for b in range(a, p):
                jb = b // n_lags
                tb = b % n_lags
                t0 = seg_start + (ta if ta > tb else tb)
                acc = 0
                for t in range(t0, seg_stop):
                    acc = acc + x[ja, t - ta] * x[jb, t - tb]
                c[a, b] = acc
                c[b, a] = acc
        for i_y in prange(n_y, schedule='static'):
            acc = 0
            for t in range(seg_start, seg_stop):
                acc = acc + y[i_y, t] * y[i_y, t]
            e[i_y] = acc
            for j in range(n_x):
                for tau in range(n_lags):
                    acc = 0
                    for t in range(seg_start + tau, seg_stop):
                        acc = acc + y[i_y, t] * x[j, t - tau]
                    g[i_y, j * n_lags + tau] = acc
    return np.asarray(c), np.asarray(g), np.asarray(e)


def gram_boosting_runs(
        FLOAT64[:, ::1] g0,  # (n_y, p) X_train y_train
        FLOAT64[:, ::1] gv0,  # (n_y, p) X_val y_val
        FLOAT64[:, ::1] c_train,  # (p, p)
        FLOAT64[:, ::1] c_val,  # (p, p)
        FLOAT64[::1] e_train0,  # (n_y,) sum(y_train ** 2)
        FLOAT64[::1] e_val0,  # (n_y,) sum(y_val ** 2)
        double delta,
        int num_threads,
):
    """Boosting (error='l2', selective_stopping=0, mindelta=delta) for each channel, from Gram matrices

    Parameters
    ----------
    g0
        Correlation of each channel's training data with each lagged predictor (``gram_setup`` output ``g``).
    gv0
        The same for the validation data.
    c_train
        Lagged predictor cross-products of the training data (``gram_setup`` output ``c``).
    c_val
        The same for the validation data.
    e_train0
        Sum of squares of each channel's training data.
    e_val0
        Sum of squares of each channel's validation data.
    delta
        Step size.
    num_threads
        Number of OpenMP threads.

    Returns
    -------
    h : (n_y, p)
        Kernel at the step with the lowest validation error.
    n_steps : (n_y,)
        Number of steps taken (including steps after the best one).
    """
    cdef:
        Py_ssize_t n_y = g0.shape[0]
        Py_ssize_t p = g0.shape[1]
        FLOAT64[:, ::1] h = np.zeros((n_y, p))
        INT64[::1] n_steps = np.zeros(n_y, np.int64)
        Py_ssize_t i_y
        FLOAT64 * g
        FLOAT64 * gv
        INT64 * hist_k
        FLOAT64 * hist_d

    with nogil, parallel(num_threads=num_threads):
        g = <FLOAT64 *> malloc(sizeof(FLOAT64) * p)
        gv = <FLOAT64 *> malloc(sizeof(FLOAT64) * p)
        hist_k = <INT64 *> malloc(sizeof(INT64) * MAX_STEPS)
        hist_d = <FLOAT64 *> malloc(sizeof(FLOAT64) * MAX_STEPS)
        for i_y in prange(n_y, schedule='guided'):
            n_steps[i_y] = gram_boosting_run(g0[i_y], gv0[i_y], c_train, c_val, e_train0[i_y], e_val0[i_y], delta, h[i_y], g, gv, hist_k, hist_d)
        free(g)
        free(gv)
        free(hist_k)
        free(hist_d)
    return np.asarray(h), np.asarray(n_steps)


cdef INT64 gram_boosting_run(
        FLOAT64[::1] g0,
        FLOAT64[::1] gv0,
        FLOAT64[:, ::1] c_train,
        FLOAT64[:, ::1] c_val,
        double e_train,
        double e_test,
        double delta,
        FLOAT64[::1] h,
        # buffers
        FLOAT64 * g,
        FLOAT64 * gv,
        INT64 * hist_k,
        FLOAT64 * hist_d,
) noexcept nogil:
    cdef:
        Py_ssize_t p = g0.shape[0]
        Py_ssize_t i, j, k, i_step, n_applied = 0, n_keep = 0
        double best_test = inf, e_prev = inf, e_prev2 = inf
        double e_add, e_sub, e_new, e_min, d, d_new, s_k, prev_d = 0
        Py_ssize_t prev_k = -1

    for i in range(p):
        g[i] = g0[i]
        gv[i] = gv0[i]

    for i_step in range(MAX_STEPS):
        # stopping rule, as in boosting_run()
        if e_test < best_test:
            best_test = e_test
            n_keep = n_applied
        elif e_test > e_prev and i_step >= 2:
            if i_step > 10 and e_test > e_prev2:
                break
        e_prev2 = e_prev
        e_prev = e_test

        # candidates: E +/- = E -/+ 2 delta g_k + delta^2 C_kk
        e_min = inf
        k = -1
        d = 0
        for i in range(p):
            s_k = delta * delta * c_train[i, i]
            e_add = e_train - 2 * delta * g[i] + s_k
            e_sub = e_train + 2 * delta * g[i] + s_k
            if e_add > e_sub:
                e_new = e_sub
                d_new = -delta
            else:
                e_new = e_add
                d_new = delta
            if e_new < e_min:
                e_min = e_new
                k = i
                d = d_new
        if e_min > e_train:
            break  # delta halving would go below mindelta
        if k == prev_k and d == -prev_d:
            break  # moving in circles

        # apply: O(p)
        hist_k[n_applied] = k
        hist_d[n_applied] = d
        n_applied += 1
        e_test = e_test - 2 * d * gv[k] + d * d * c_val[k, k]
        for j in range(p):
            g[j] -= d * c_train[k, j]
            gv[j] -= d * c_val[k, j]
        e_train = e_min
        prev_k = k
        prev_d = d

    # roll back to the best validation step
    for i in range(p):
        h[i] = 0
    for i in range(n_keep):
        h[hist_k[i]] += hist_d[i]
    return n_applied


# ---------------------------------------------------------------------------
# Multiple splits, padding and selective stopping (same arguments as boosting_runs)
# ---------------------------------------------------------------------------
# Eelbrain restarts the convolution at the boundaries of every training and validation segment, padding x with x_pads.
# The lagged design matrix of a split therefore depends on its segments. The data is cut into pieces at all
# segment boundaries; the Gram matrices of each piece are computed once (with padding at the piece boundaries),
# and those of a segment that spans several pieces are the sum of the piece Gram matrices plus a correction
# for the rows next to each internal piece boundary, where the merged segment has data instead of padding.

ctypedef np.int8_t INT8


def padded_x(
        FLOAT64[:, ::1] x,  # (n_x, n_times)
        FLOAT64[::1] x_pads,  # (n_x,)
        Py_ssize_t seg_start,
        Py_ssize_t seg_stop,
        Py_ssize_t lag_start,
        Py_ssize_t n_lags,
):
    """Copy of one segment of ``x`` with padding, so that lag ``l`` at row ``t`` is ``xp[:, margin + t - seg_start - l]``

    Returns
    -------
    xp : (n_x, margin + n + margin_post)
        Padded segment.
    margin : int
        Number of padding samples before the segment.
    """
    margin = max(lag_start + n_lags - 1, 0)
    margin_post = max(-lag_start, 0)
    n = seg_stop - seg_start
    xp = np.empty((x.shape[0], margin + n + margin_post))
    xp[:] = np.asarray(x_pads)[:, None]
    xp[:, margin:margin + n] = np.asarray(x)[:, seg_start:seg_stop]
    return xp, margin


def segment_gram(
        FLOAT64[:, :] y,  # (n_y, n_times)
        FLOAT64[:, ::1] x,  # (n_x, n_times)
        FLOAT64[::1] x_pads,  # (n_x,)
        Py_ssize_t seg_start,
        Py_ssize_t seg_stop,
        Py_ssize_t lag_start,
        Py_ssize_t n_lags,
        int num_threads,
):
    """Gram matrices of one segment, with the convolution restarting at the segment boundaries (implicit lags)

    Parameters
    ----------
    y
        Dependent variables.
    x
        Predictors.
    x_pads
        Value of each predictor outside the segment.
    seg_start
        First sample of the segment.
    seg_stop
        End of the segment (exclusive).
    lag_start
        First lag (samples), the same for all predictors.
    n_lags
        Number of lags.
    num_threads
        Number of OpenMP threads.

    Returns
    -------
    c : (p, p)
        Lagged predictor cross-products (``p = n_x * n_lags``, predictor-major).
    g : (n_y, p)
        Cross-products of ``y`` with each lagged predictor.
    e : (n_y,)
        Sum of squares of ``y``.
    """
    xp_array, margin_ = padded_x(x, x_pads, seg_start, seg_stop, lag_start, n_lags)
    cdef:
        FLOAT64[:, ::1] xp = xp_array
        Py_ssize_t margin = margin_
        Py_ssize_t n = seg_stop - seg_start
        Py_ssize_t n_y = y.shape[0]
        Py_ssize_t n_x = x.shape[0]
        Py_ssize_t p = n_x * n_lags
        FLOAT64[:, ::1] c = np.zeros((p, p))
        FLOAT64[:, ::1] g = np.zeros((n_y, p))
        FLOAT64[::1] e = np.zeros(n_y)
        Py_ssize_t a, b, ja, jb, oa, ob, t, i_y, k
        double acc

    with nogil, parallel(num_threads=num_threads):
        for a in prange(p, schedule='guided'):
            ja = a // n_lags
            oa = margin - lag_start - a % n_lags
            for b in range(a, p):
                jb = b // n_lags
                ob = margin - lag_start - b % n_lags
                acc = 0
                for t in range(n):
                    acc = acc + xp[ja, oa + t] * xp[jb, ob + t]
                c[a, b] = acc
                c[b, a] = acc
        for i_y in prange(n_y, schedule='static'):
            acc = 0
            for t in range(n):
                acc = acc + y[i_y, seg_start + t] * y[i_y, seg_start + t]
            e[i_y] = acc
            for k in range(p):
                oa = margin - lag_start - k % n_lags
                ja = k // n_lags
                acc = 0
                for t in range(n):
                    acc = acc + y[i_y, seg_start + t] * xp[ja, oa + t]
                g[i_y, k] = acc
    return np.asarray(c), np.asarray(g), np.asarray(e)


def cross_products(
        FLOAT64[:, ::1] a,  # (n_rows, p)
        int num_threads,
):
    "``a.T @ a`` without BLAS"
    cdef:
        Py_ssize_t n_rows = a.shape[0]
        Py_ssize_t p = a.shape[1]
        FLOAT64[:, ::1] out = np.zeros((p, p))
        Py_ssize_t i, j, t
        double acc

    with nogil, parallel(num_threads=num_threads):
        for i in prange(p, schedule='guided'):
            for j in range(i, p):
                acc = 0
                for t in range(n_rows):
                    acc = acc + a[t, i] * a[t, j]
                out[i, j] = acc
                out[j, i] = acc
    return np.asarray(out)


@cython.wraparound(True)
def boundary_correction(
        y: np.ndarray,  # (n_y, n_times)
        x: np.ndarray,  # (n_x, n_times)
        x_pads: np.ndarray,  # (n_x,)
        boundary: int,
        lag_start: int,
        n_lags: int,
        num_threads: int,
):
    """Change in the Gram matrices when the pieces on either side of ``boundary`` are merged into one segment

    Only the rows within one kernel length of the boundary change: in the merged segment, lags that reach across the
    boundary see data instead of padding. Assumes that both pieces are longer than the kernel.

    Returns
    -------
    c : (p, p)
        Correction for ``segment_gram`` output ``c``.
    g : (n_y, p)
        Correction for ``segment_gram`` output ``g``.
    """
    n_x = x.shape[0]
    p = n_x * n_lags
    x_array = np.asarray(x)
    rows = np.arange(boundary - max(-lag_start, 0), boundary + max(lag_start + n_lags - 1, 0))
    lags = lag_start + np.arange(n_lags)
    source = rows[:, None] - lags[None, :]  # (n_rows, n_lags)
    if source.min() < 0 or source.max() >= x_array.shape[1]:
        raise ValueError(f"{boundary=}: kernel extends beyond the data")
    merged = x_array[:, source].transpose(1, 0, 2)  # (n_rows, n_x, n_lags)
    same_piece = (rows[:, None] < boundary) == (source < boundary)
    restarted = np.where(same_piece[:, None, :], merged, np.asarray(x_pads)[None, :, None])
    merged = np.ascontiguousarray(merged.reshape(len(rows), p))
    restarted = np.ascontiguousarray(restarted.reshape(len(rows), p))
    c = cross_products(merged, num_threads) - cross_products(restarted, num_threads)
    y_rows = np.asarray(y)[:, rows]  # (n_y, n_rows)
    g = ((merged - restarted)[None, :, :] * y_rows[:, :, None]).sum(1)
    return c, g


@cython.wraparound(True)
def split_grams(
        y: np.ndarray,  # (n_y, n_times)
        x: np.ndarray,  # (n_x, n_times)
        x_pads: np.ndarray,  # (n_x,)
        split_train: np.ndarray,  # (n_splits, n_segments, 2), padded with -1
        split_validate: np.ndarray,
        lag_start: int,
        n_lags: int,
        num_threads: int,
):
    """Training and validation Gram matrices of each split (arguments as for ``boosting_runs``)

    Returns
    -------
    c_train : (n_splits, p, p)
    g_train : (n_splits, n_y, p)
    e_train : (n_splits, n_y)
    c_val : (n_splits, p, p)
    g_val : (n_splits, n_y, p)
    e_val : (n_splits, n_y)
    """
    splits = [[[(int(start), int(stop)) for start, stop in np.asarray(segments) if start >= 0] for segments in split] for split in (split_train, split_validate)]
    boundaries = sorted({index for kind in splits for split in kind for segment in split for index in segment})
    pieces = list(zip(boundaries[:-1], boundaries[1:]))
    interior = boundaries[1:-1]
    piece_grams = [segment_gram(y, x, x_pads, start, stop, lag_start, n_lags, num_threads) for start, stop in pieces]
    corrections = [boundary_correction(y, x, x_pads, boundary, lag_start, n_lags, num_threads) for boundary in interior]
    piece_total = [sum(arrays[1:], arrays[0]) for arrays in zip(*piece_grams)]
    correction_total = [sum(arrays[1:], arrays[0]) for arrays in zip(*corrections)]
    n_y, p = piece_total[1].shape

    out = []
    for kind in splits:
        c_out = np.empty((len(kind), p, p))
        g_out = np.empty((len(kind), n_y, p))
        e_out = np.empty((len(kind), n_y))
        for c, g, e, segments in zip(c_out, g_out, e_out, kind):
            # a segment is the sum of its pieces and of the corrections for the boundaries inside it
            in_pieces = [any(start <= piece_start and piece_stop <= stop for start, stop in segments) for piece_start, piece_stop in pieces]
            in_interior = [any(start < boundary < stop for start, stop in segments) for boundary in interior]
            n_direct = sum(in_pieces) + sum(in_interior)
            n_complement = 2 + len(in_pieces) - sum(in_pieces) + len(in_interior) - sum(in_interior)
            if n_direct <= n_complement:
                # add what is included
                c[:] = 0
                g[:] = 0
                e[:] = 0
                for (c_i, g_i, e_i), used in zip(piece_grams, in_pieces):
                    if used:
                        c += c_i
                        g += g_i
                        e += e_i
                for (c_i, g_i), used in zip(corrections, in_interior):
                    if used:
                        c += c_i
                        g += g_i
            else:
                # subtract what is excluded from the totals
                c[:] = piece_total[0]
                g[:] = piece_total[1]
                e[:] = piece_total[2]
                c += correction_total[0]
                g += correction_total[1]
                for (c_i, g_i, e_i), used in zip(piece_grams, in_pieces):
                    if not used:
                        c -= c_i
                        g -= g_i
                        e -= e_i
                for (c_i, g_i), used in zip(corrections, in_interior):
                    if not used:
                        c -= c_i
                        g -= g_i
        out.append((c_out, g_out, e_out))
    (c_train, g_train, e_train), (c_val, g_val, e_val) = out
    return c_train, g_train, e_train, c_val, g_val, e_val


def gram_split_runs(
        FLOAT64[:, :, ::1] c_train,  # (n_splits, p, p)
        FLOAT64[:, :, ::1] g_train,  # (n_splits, n_y, p)
        FLOAT64[:, ::1] e_train,  # (n_splits, n_y)
        FLOAT64[:, :, ::1] c_val,
        FLOAT64[:, :, ::1] g_val,
        FLOAT64[:, ::1] e_val,
        Py_ssize_t n_lags,
        double delta,
        double mindelta,
        int selective_stopping,
        int num_threads,
):
    """Boosting (``error='l2'``) for each split and channel from Gram matrices, like ``boosting_runs``

    Same candidate order, delta halving, selective stopping, stopping rule and rollback as ``boosting_run``.

    Parameters
    ----------
    c_train
        Training Gram matrix of each split (``split_grams``).
    g_train
        Training cross-products of each split and channel.
    e_train
        Training sum of squares of each split and channel.
    c_val
        The same as ``c_train`` for the validation data.
    g_val
        The same as ``g_train`` for the validation data.
    e_val
        The same as ``e_train`` for the validation data.
    n_lags
        Number of lags per predictor.
    delta
        Step size.
    mindelta
        Smallest step size for delta halving.
    selective_stopping
        Selective stopping parameter, as in ``boosting``.
    num_threads
        Number of OpenMP threads.

    Returns
    -------
    hs : (n_splits, n_y, n_x, n_lags)
        Kernels.
    failed : (n_splits, n_y)
        1 when the validation error never improved, 2 when the iteration limit was exceeded.
    n_steps : (n_splits, n_y)
        Number of iterations.
    """
    cdef:
        Py_ssize_t n_splits = g_train.shape[0]
        Py_ssize_t n_y = g_train.shape[1]
        Py_ssize_t p = g_train.shape[2]
        Py_ssize_t n_x = p // n_lags
        Py_ssize_t n_total = n_splits * n_y
        FLOAT64[:, :, ::1] hs = np.zeros((n_splits, n_y, p))
        INT8[:, ::1] failed = np.zeros((n_splits, n_y), np.int8)
        INT64[:, ::1] n_steps = np.zeros((n_splits, n_y), np.int64)
        Py_ssize_t i, i_y, i_split
        FLOAT64 * g
        FLOAT64 * gv
        INT8 * x_active
        INT64 * s_step
        INT64 * s_k
        FLOAT64 * s_d
        FLOAT64 * s_test
        FLOAT64 * s_train

    with nogil, parallel(num_threads=num_threads):
        g = <FLOAT64 *> malloc(sizeof(FLOAT64) * p)
        gv = <FLOAT64 *> malloc(sizeof(FLOAT64) * p)
        x_active = <INT8 *> malloc(sizeof(INT8) * n_x)
        s_step = <INT64 *> malloc(sizeof(INT64) * (MAX_STEPS + 1))
        s_k = <INT64 *> malloc(sizeof(INT64) * (MAX_STEPS + 1))
        s_d = <FLOAT64 *> malloc(sizeof(FLOAT64) * (MAX_STEPS + 1))
        s_test = <FLOAT64 *> malloc(sizeof(FLOAT64) * (MAX_STEPS + 1))
        s_train = <FLOAT64 *> malloc(sizeof(FLOAT64) * (MAX_STEPS + 1))
        for i in prange(n_total, schedule='guided'):
            i_y = i // n_splits
            i_split = i % n_splits
            failed[i_split, i_y] = gram_split_run(c_train[i_split], g_train[i_split, i_y], e_train[i_split, i_y], c_val[i_split], g_val[i_split, i_y], e_val[i_split, i_y], n_lags, delta, mindelta, selective_stopping, hs[i_split, i_y], &n_steps[i_split, i_y], g, gv, x_active, s_step, s_k, s_d, s_test, s_train)
        free(g)
        free(gv)
        free(x_active)
        free(s_step)
        free(s_k)
        free(s_d)
        free(s_test)
        free(s_train)
    return np.asarray(hs).reshape((n_splits, n_y, n_x, n_lags)), np.asarray(failed), np.asarray(n_steps)


cdef inline double apply_step(
        Py_ssize_t k,
        double d,
        double e_val,
        FLOAT64[:, ::1] c_train,
        FLOAT64[:, ::1] c_val,
        FLOAT64[::1] h,
        FLOAT64 * g,
        FLOAT64 * gv,
) noexcept nogil:
    "Add ``d`` to ``h[k]``, update the cross-products with the residual and return the new validation error"
    cdef Py_ssize_t j
    e_val = e_val - 2 * d * gv[k] + d * d * c_val[k, k]
    h[k] += d
    for j in range(h.shape[0]):
        g[j] -= d * c_train[k, j]
        gv[j] -= d * c_val[k, j]
    return e_val


cdef INT8 gram_split_run(
        FLOAT64[:, ::1] c_train,
        FLOAT64[::1] g0,
        double e_train0,
        FLOAT64[:, ::1] c_val,
        FLOAT64[::1] gv0,
        double e_val,
        Py_ssize_t n_lags,
        double delta,
        double mindelta,
        int selective_stopping,
        FLOAT64[::1] h,
        INT64 * n_steps,
        # buffers
        FLOAT64 * g,
        FLOAT64 * gv,
        INT8 * x_active,
        INT64 * s_step,  # history stack: iteration of each step (-1 for the initial state)
        INT64 * s_k,  # lagged predictor (-1 for steps that did not change h)
        FLOAT64 * s_d,  # change of h (0 for steps that did not change h)
        FLOAT64 * s_test,  # validation error after the step
        FLOAT64 * s_train,  # training error after the step
) noexcept nogil:
    cdef:
        Py_ssize_t p = g0.shape[0]
        Py_ssize_t n_x = p // n_lags
        Py_ssize_t n_x_active = n_x
        Py_ssize_t i, j, k, i_step, top = 0, best_step = -1
        Py_ssize_t undo, n_bad
        double best_test = inf
        double e_test, e_cur, e_add, e_sub, e_new, e_min, d, d_new, s_kk

    for i in range(p):
        h[i] = 0
        g[i] = g0[i]
        gv[i] = gv0[i]
    for i in range(n_x):
        x_active[i] = 1
    s_step[0] = -1
    s_k[0] = -1
    s_d[0] = 0
    s_train[0] = e_train0

    for i_step in range(MAX_STEPS):
        n_steps[0] = i_step + 1
        # evaluate the current h
        e_test = e_val
        s_test[top] = e_test

        # stopping conditions
        if e_test < best_test:
            best_test = e_test
            best_step = s_step[top]
        elif i_step >= 2 and e_test > s_test[top - 1]:
            j = top - 1
            if selective_stopping:
                undo = 1
                if selective_stopping > 1:
                    # only stop if the predictor overfits n times without intermittent improvement
                    n_bad = 1
                    while True:
                        undo += 1
                        if s_k[j] // n_lags == s_k[top] // n_lags and s_k[j] >= 0:
                            if j > 0 and s_test[j] > s_test[j - 1]:
                                n_bad += 1
                                if n_bad == selective_stopping:
                                    break
                            else:
                                undo = 0
                                break
                        j -= 1
                        if j < 0 or s_test[j] > e_test:
                            undo = 0
                            break
                if undo:
                    # disable the predictor and revert its last step(s)
                    x_active[s_k[top] // n_lags] = 0
                    n_x_active -= 1
                    if n_x_active == 0:
                        break
                    for i in range(undo):
                        if s_d[top] != 0:
                            e_val = apply_step(s_k[top], -s_d[top], e_val, c_train, c_val, h, g, gv)
                        top -= 1
            elif i_step > 10 and j > 0 and e_test > s_test[j - 1]:
                break

        # candidates: E -/+ 2 delta g_k + delta^2 C_kk
        e_cur = s_train[top]
        e_min = inf
        k = -1
        d = 0
        for i in range(p):
            if x_active[i // n_lags] == 0:
                continue
            s_kk = delta * delta * c_train[i, i]
            e_add = e_cur - 2 * delta * g[i] + s_kk
            e_sub = e_cur + 2 * delta * g[i] + s_kk
            if e_add > e_sub:
                e_new = e_sub
                d_new = -delta
            else:
                e_new = e_add
                d_new = delta
            if e_new < e_min:
                e_min = e_new
                k = i
                d = d_new
        top += 1
        s_step[top] = i_step
        s_test[top] = s_test[top - 1]
        s_k[top] = k
        s_d[top] = d
        s_train[top] = e_min

        # no improvement: reduce delta
        if e_min > s_train[top - 1]:
            s_train[top] = s_train[top - 1]
            s_d[top] = 0
            s_k[top] = -1
            delta *= 0.5
            if delta >= mindelta:
                continue
            else:
                break

        # moving in circles
        if d == -s_d[top - 1] and k == s_k[top - 1]:
            s_d[top] = 0
            break

        e_val = apply_step(k, d, e_val, c_train, c_val, h, g, gv)
    else:
        return 2

    # roll back to the best validation step
    if best_step > -1:
        while s_step[top] > best_step:
            if s_d[top] != 0:
                h[s_k[top]] -= s_d[top]
            top -= 1
        return 0
    return 1
