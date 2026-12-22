"""LANDER core for static, single-runway aircraft landing.

Build next to this file on Linux with GCC and use Python 3 with NumPy:
    g++ -O3 -std=c++17 -shared -fPIC lander.cpp -o _lander.so

Call solve(aircraft, separation, weights=weights) for learned screening and
joint repair. For learned inference, pass model.numpy_weights() from ranker.py.
Without external weights only initialization and repair run.
"""

import ctypes as ct
from pathlib import Path
from time import perf_counter

import numpy as np


def _native():
    lib = ct.CDLL(str(Path(__file__).resolve().with_name("_lander.so")))
    arr = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.lander_init.argtypes = [ct.c_int, arr, arr, arr]
    lib.lander_init.restype = ct.c_int
    lib.lander_repair.argtypes = [ct.c_int, arr, arr, arr, arr, ct.c_int, ct.c_double]
    lib.lander_repair.restype = ct.c_int64
    costs = np.ctypeslib.ndpointer(dtype=np.int64, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.lander_evaluate.argtypes = [ct.c_int, arr, arr, arr, arr, ct.c_int, costs]
    lib.lander_evaluate.restype = ct.c_int64
    return lib


def _pack(aircraft, separation):
    plane = np.asarray(aircraft, dtype=np.float64)
    gaps = np.asarray(separation, dtype=np.float64)
    if plane.ndim != 2 or plane.shape[1] != 6 or not 1 <= len(plane) <= 512:
        raise ValueError("Expected 1 to 512 aircraft, each with six fields")
    n = len(plane)
    if gaps.shape != (n, n) or not np.isfinite(gaps).all() or not np.isfinite(plane).all():
        raise ValueError("Expected finite data and an n by n separation matrix")
    times = plane[:, 1:4]
    if np.any(np.abs(times) > 1e8) or np.any(np.diff(times) < 0):
        raise ValueError("Require |time| <= 10^8 and earliest <= target <= latest")
    if np.any(times != np.rint(times)) or np.any(gaps != np.rint(gaps)):
        raise ValueError("Windows, targets and gaps must use integer seconds")
    if gaps.min() < 0 or gaps.max() > 99999 or np.any(gaps[~np.eye(n, dtype=bool)] == 99999):
        raise ValueError("Require nonnegative gaps below 99999 off the diagonal")
    rates = plane[:, 4:] * 100
    if (np.any(rates < 1 - 1e-8) or np.any(rates > 1e8)
            or np.any(np.abs(rates - np.rint(rates)) > 1e-7)):
        raise ValueError("Rates must be positive with at most two decimals and <= 10^6")
    data = np.column_stack((times, np.rint(rates), gaps))
    return np.ascontiguousarray(data, dtype=np.int32), plane[:, 0]


def _candidates(data, appearance, p, t):
    """Return (source, destination, swap) rows and the 37 ranking features."""
    n = len(p)
    early, target, late, g, h = data[:, :5].astype(float).T
    g, h = g / 100, h / 100
    gaps = data[:, 5:]
    span = max(1., late.max() - early.min())
    delta = t - target
    costs = np.maximum(-g * delta, h * delta)[p]
    total = max(costs.sum(), 1.)
    slack = t[p[1:]] - t[p[:-1]] - gaps[p[:-1], p[1:]]
    edge = 1 / (1 + np.maximum(0, slack))
    adjacent = np.maximum(np.r_[edge, 0], np.r_[0, edge])
    window = 1 / (1 + np.minimum(t - early, late - t)[p] / span)
    lengths = np.diff(np.r_[0, 1 + np.flatnonzero(slack > 0), n])
    run = np.repeat(lengths, lengths)

    def norm(x):
        return (x - x.min()) / (np.ptp(x) + 1e-9)

    pressure = (0.42 * norm(costs) + 0.18 * norm(abs(delta[p]) / span)
                + 0.20 * norm(adjacent) + 0.12 * norm(run) + 0.08 * norm(window)
                + 1e-6 * (1 - np.arange(n) / n))
    sources = np.argsort(-pressure, kind="stable")[:24]
    offsets = [-5, -3, -2, -1, 1, 2, 3, 5, -2, -1, 1, 2]
    a = np.repeat(sources, len(offsets))
    b = a + np.tile(offsets, len(sources))
    swap = np.tile(np.arange(len(offsets)) >= 8, len(sources))
    valid = (b >= 0) & (b < n)
    a, b, swap = a[valid], b[valid], swap[valid]
    i = p[a]

    # All four neighborhood gaps refer to the incumbent before the edit.
    offdiag = gaps.astype(float)
    np.fill_diagonal(offdiag, np.nan)
    mean_gap = np.nanmean(offdiag)
    scale = max(np.nanmax(offdiag), 1.)
    row_mean = np.nanmean(offdiag, axis=1)

    def sep(x, y, present):
        s = gaps[x, y]
        return np.where(present & (s < 99999), s, mean_gap)

    left = sep(p[a - 1], i, a > 0)
    right = sep(i, p[(a + 1) % n], a + 1 < n)
    new_left = sep(p[b - 1], i, b > 0)
    new_right = sep(i, p[b], True)
    inversion = (np.where(b > 0, np.maximum(0, target[p[b - 1]] - target[i]), 0)
                 + np.maximum(0, target[i] - target[p[b]]))
    penalty = max(1., g.max(), h.max())
    features = [
        ~swap, swap, 0, n / 500, a / (n - 1), b / (n - 1), (b - a) / (n - 1),
        abs(b - a) / (n - 1), 1 / n, (appearance[i] - early.min()) / span,
        (early[i] - early.min()) / span, (target[i] - early.min()) / span,
        (late[i] - early.min()) / span, (target[i] - early[i]) / span,
        (late[i] - target[i]) / span, g[i] / penalty, h[i] / penalty,
        row_mean[i] / scale, costs[a] / total, np.maximum(-delta[i], 0) / span,
        np.maximum(delta[i], 0) / span, (t[i] - early[i]) / span, (late[i] - t[i]) / span,
        adjacent[a], adjacent[b], run[a] / n, left / scale, right / scale,
        new_left / scale, new_right / scale, (new_left + new_right - left - right) / scale,
        inversion / span, costs.mean() / total, costs.max() / total, run.mean() / n,
        costs.std() / max(costs.max(), 1.), edge.mean(),
    ]
    x = np.empty((len(a), 37), dtype=np.float32)
    for col, value in enumerate(features):
        x[:, col] = value
    return np.column_stack((a, b, swap)).astype(np.int32), x


def rank(x, weights):
    """Frozen MLP. Supply (W, b, gamma, beta) twice, then (W, b) twice."""
    shapes = [(128, 37), (128,), (128,), (128,), (128, 128), (128,), (128,),
              (128,), (64, 128), (64,), (1, 64), (1,)]
    w = [np.asarray(tensor, dtype=np.float32) for tensor in weights]
    if [a.shape for a in w] != shapes:
        raise ValueError(f"Expected ranker weight shapes {shapes}")
    for j in (0, 4, 8):
        x = x @ w[j].T + w[j + 1]
        if j != 8:
            x = x - x.mean(axis=1, keepdims=True)
            x = x / np.sqrt((x * x).mean(axis=1, keepdims=True) + 1e-5)
            x = x * w[j + 2] + w[j + 3]
        with np.errstate(over="ignore"):
            x = x / (1 + np.exp(-x))
    scores = (x @ w[10].T + w[11]).ravel()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite ranker output")
    return scores


def solve(aircraft, separation, *, weights=None, seconds=None):
    """Return (zero-based landing order, times indexed by aircraft ID, cost).

    Each aircraft row is (appearance, earliest, target, latest, early rate, late rate).
    Times and directed separations use seconds. S[i,j] is the gap after i before j.
    Supply the 12 arrays specified by rank() to enable a single top-24 screening pass.
    The optional time budget is soft. An infeasible target order raises ValueError
    and does not establish that every other order is infeasible.
    """
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be positive and finite")
    data, appearance = _pack(aircraft, separation)
    n = len(data)
    lib = _native()
    order = np.empty(n, dtype=np.int32)
    times = np.empty_like(order)
    start = perf_counter()
    status = lib.lander_init(n, data, order, times)
    if status == 1:
        raise ValueError("Directed triangle inequality violated")
    if status == 2:
        raise ValueError("Initialization failed: infeasible target order")
    if status:
        raise RuntimeError("Initialization failed")
    moves = np.empty((0, 3), dtype=np.int32)
    if weights is not None and n > 1:
        candidates, x = _candidates(data, appearance, order, times)
        top = np.argsort(-rank(x, weights), kind="stable")[:24]
        moves = np.ascontiguousarray(candidates[top])
    remaining = np.inf if seconds is None else seconds - (perf_counter() - start) - 0.08
    cost = lib.lander_repair(n, data, order, times, moves, len(moves), remaining)
    if cost < 0:
        raise RuntimeError("Joint repair failed")
    return order, times, cost / 100


def move_samples(aircraft, separation, order):
    """Return moves, features and immediate PAVA rewards for one feasible state.

    Each move is (source position, destination position, is_swap). Positions
    and aircraft IDs start at zero. Every trial uses the same unmodified order.
    """
    data, appearance = _pack(aircraft, separation)
    n = len(data)
    p = np.asarray(order)
    if p.shape != (n,) or not np.array_equal(np.sort(p), np.arange(n)):
        raise ValueError("Expected a permutation of the aircraft IDs")
    p = np.array(p, dtype=np.int32, order="C", copy=True)
    t = np.empty_like(p)
    lib = _native()
    moves = np.empty((0, 3), np.int32)
    q = lib.lander_evaluate(n, data, p, t, moves, 0, np.empty(0, np.int64))
    if q == -2:
        raise ValueError("Directed triangle inequality violated")
    if q == -3:
        raise ValueError("Training order is infeasible")
    if q < 0:
        raise RuntimeError("Failed to decode training order")
    if n == 1:
        return moves, np.empty((0, 37), np.float32), np.empty(0, np.float32)
    moves, x = _candidates(data, appearance, p, t)
    costs = np.empty(len(moves), dtype=np.int64)
    if lib.lander_evaluate(n, data, p, t, moves, len(moves), costs) != q:
        raise RuntimeError("Failed to evaluate candidate moves")
    rewards = np.where(costs < 0, -abs(q), q - costs) / 100
    return moves, x, rewards.astype(np.float32)
