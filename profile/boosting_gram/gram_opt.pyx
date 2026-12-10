# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False, language_level=3
"""Gram-matrix boosting (L2), same structure as eelbrain._trf._boosting_opt.boosting_runs

One run per channel, parallelized with prange over channels; same candidate set, stopping rule and rollback
(selective_stopping=0, mindelta=delta). The only difference is how the candidate errors are obtained:
from the recursively updated correlation g = X r (O(p) per step) instead of scanning the residual (O(p * n) per step).
"""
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
