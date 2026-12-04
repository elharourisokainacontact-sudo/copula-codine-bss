from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_repo_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from repo_bootstrap import REPO_ROOT

import math
import numpy as np
from numba import njit

PERIOD = np.pi / 2
TIE_TOLERANCE = 1e-12
EVALUATOR_TOLERANCE = 1e-10
REBASE_EVERY = 512
SEARCH_VERSION = "exact-rank-interval-v1"


@njit(cache=False)
def _full_sums(ranks, kernel, row):
    n = len(ranks)
    s1, s2 = float(n), 0.0
    for i in range(n):
        s2 += row[ranks[i, 0]] * row[ranks[i, 1]]
        for j in range(i):
            s1 += 2 * kernel[ranks[i, 0], ranks[j, 0]] * kernel[ranks[i, 1], ranks[j, 1]]
    return s1, s2


@njit(cache=False)
def _batch_interval_values(ranks_initial, first, second, axes, kernel, row, v3, denominator):
    ranks = ranks_initial.copy()
    n = len(ranks)
    values = np.empty(len(first) + 1)
    s1, s2 = _full_sums(ranks, kernel, row)
    values[0] = math.sqrt(max(s1/(n*n) - 2*s2/(n*n*n) + v3, 0.0) / denominator)
    for event in range(len(first)):
        a, b, axis = first[event], second[event], axes[event]
        other = 1 - axis
        ra, rb = ranks[a, axis], ranks[b, axis]
        if abs(ra-rb) != 1:
            raise RuntimeError("Non-adjacent rank crossing; exact search aborted")
        oa, ob = ranks[a, other], ranks[b, other]
        delta = 0.0
        for j in range(n):
            if j != a and j != b:
                delta += (kernel[rb, ranks[j, axis]] - kernel[ra, ranks[j, axis]]) * (kernel[oa, ranks[j, other]] - kernel[ob, ranks[j, other]])
        s1 += 2 * delta
        s2 += (row[rb] - row[ra]) * (row[oa] - row[ob])
        ranks[a, axis], ranks[b, axis] = rb, ra
        if (event + 1) % REBASE_EVERY == 0:
            s1, s2 = _full_sums(ranks, kernel, row)
        values[event + 1] = math.sqrt(max(s1/(n*n) - 2*s2/(n*n*n) + v3, 0.0) / denominator)
    return values


@njit(cache=False)
def _merge_interval_values(initial, event_batch, after_event):
    current = initial.copy()
    values = np.empty(len(event_batch) + 1)
    total = current.sum()
    values[0] = total / len(current)
    for i in range(len(event_batch)):
        batch = event_batch[i]
        total += after_event[i] - current[batch]
        current[batch] = after_event[i]
        if (i + 1) % REBASE_EVERY == 0:
            total = current.sum()
        values[i + 1] = total / len(current)
    return values


def _batch_events(block):
    n = len(block)
    ranks = np.empty((n, 2), dtype=np.int64)
    for axis in range(2):
        order = np.argsort(block[:, axis], kind="stable")
        if np.any(np.diff(block[order, axis]) == 0):
            raise ValueError("Tied input coordinates require separate boundary handling; exact search aborted")
        ranks[order, axis] = np.arange(n)
    first, second = np.triu_indices(n, 1)
    delta = block[first] - block[second]
    angle0 = np.mod(np.arctan2(delta[:, 0], delta[:, 1]), np.pi)
    angle1 = np.mod(np.arctan2(-delta[:, 1], delta[:, 0]), np.pi)
    valid0 = (angle0 > 0) & (angle0 < PERIOD)
    valid1 = (angle1 > 0) & (angle1 < PERIOD)
    if not np.all(valid0 ^ valid1):
        raise ValueError("A pair does not have exactly one interior crossing; exact search aborted")
    angles = np.where(valid0, angle0, angle1)
    order = np.argsort(angles, kind="stable")
    return ranks, angles[order], first[order], second[order], (~valid0).astype(np.int64)[order]


def exact_interval_search(z, stat, statistic_class, original_objective, return_intervals=False):
    T = stat.T
    nb, rest = divmod(len(z), T)
    blocks = [z[i*T:(i+1)*T] for i in range(nb)]
    if rest >= T // 2:
        blocks.append(z[nb*T:])
    if not blocks or any(len(b) < 2 for b in blocks):
        raise ValueError("The exact search requires at least two observations per retained batch")
    initials, angle_parts, batch_parts, value_parts = [], [], [], []
    sizes = []
    for batch, block in enumerate(blocks):
        n = len(block)
        local_stat = stat if n == T else statistic_class(n, stat.n, stat.sigma)
        ranks, angles, first, second, axes = _batch_events(block)
        g = np.arange(1, n+1) / n
        kernel = np.exp(-(g[:, None]-g[None, :])**2 / (2*stat.sigma**2))
        values = _batch_interval_values(ranks, first, second, axes, kernel, local_stat.row, local_stat.v3, local_stat.b)
        initials.append(values[0]); angle_parts.append(angles)
        batch_parts.append(np.full(len(angles), batch, dtype=np.int64))
        value_parts.append(values[1:]); sizes.append(n)
    events = np.concatenate(angle_parts)
    order = np.argsort(events, kind="stable")
    events = events[order]
    if np.any(np.diff(events) == 0):
        raise ValueError("Coincident crossing angles require explicit joint tie handling; exact search aborted")
    boundaries = np.r_[0.0, events, PERIOD]
    midpoints = boundaries[:-1] + (boundaries[1:]-boundaries[:-1])/2
    if not np.all((midpoints > boundaries[:-1]) & (midpoints < boundaries[1:])):
        raise ArithmeticError("An interval has no float64 interior midpoint; exact search aborted")
    values = _merge_interval_values(np.array(initials), np.concatenate(batch_parts)[order], np.concatenate(value_parts)[order])
    if not np.all(np.isfinite(values)):
        raise FloatingPointError("Nonfinite interval criterion")

    candidates = np.flatnonzero(values <= values.min() + TIE_TOLERANCE + 2*EVALUATOR_TOLERANCE)
    direct = np.array([original_objective(z, float(midpoints[i]), stat) for i in candidates])
    gaps = np.abs(direct-values[candidates])
    if np.max(gaps) > EVALUATOR_TOLERANCE:
        raise ArithmeticError("Incremental and original criteria disagree at a candidate midpoint")
    direct_min = float(direct.min())
    choice = int(np.flatnonzero(direct <= direct_min + TIE_TOLERANCE)[0])
    index = int(candidates[choice])
    result = dict(angle=float(midpoints[index]), value=float(direct[choice]),
                  meta=dict(search_version=SEARCH_VERSION, interval_count=len(values),
                            crossing_count=len(events), retained_batch_sizes=sizes,
                            interval_index=index, interval_lower=float(boundaries[index]),
                            interval_upper=float(boundaries[index+1]),
                            tie_tolerance=TIE_TOLERANCE, tie_rule="smallest interval midpoint within 1e-12 of the minimum",
                            rebase_every=REBASE_EVERY, original_candidate_checks=len(candidates),
                            original_evaluator_max_gap=float(gaps.max()),
                            incremental_minimum=float(values.min()), original_candidate_minimum=direct_min,
                            initial_coordinate_ties=0, coincident_crossings=0,
                            precision="float64", numba_fastmath=False))
    if return_intervals:
        result["intervals"] = dict(boundaries=boundaries, midpoints=midpoints, values=values)
    return result
