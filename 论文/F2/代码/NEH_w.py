# -*- coding: utf-8 -*-
"""
The NEH variant of paper Section 5.2 that orders the jobs by weight.

NEH inserts the jobs one at a time, each at the position that lowers WCmax
most, the jobs entering the schedule in non-increasing order of a_j + b_j.
This variant keeps the insertion step and changes only the order the jobs enter
it: non-increasing w_j first, ties broken by non-increasing a_j + b_j.  The
heaviest jobs therefore enter the schedule first and are placed where they are
least costly, and among the jobs of equal weight the long ones precede the
short ones.

Everything else is NEH.py -- the same insertion, the same evaluation, the same
benchmark harness -- imported rather than copied, so that a change of the one
reaches both.  The module is a drop-in replacement for NEH.py: it carries the
same functions and its own record label, so a driver can name it in place of
NEH.

Usage
-----
    python NEH_w.py
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import time
from typing import List, Sequence

import NEH
from NEH import (PROC_HI, _insert_best, _wcmax_fast, instance_baseline,
                 wcmax_of_order)

#: name of this module, used to tag the per-instance records
LABEL = "NEH-W"

#: where the per-instance records go when the caller names no file
RECORD_DIR = Path(__file__).resolve().parent / "记录"


def neh(a: Sequence[float], b: Sequence[float], w: Sequence[float]) -> List[int]:
    """
    The NEH variant: the jobs enter the schedule by weight, not by a_j + b_j.

    Step 1  sort the jobs by non-increasing w_j, ties by non-increasing
            a_j + b_j;
    Step 2  start the schedule with the first job of that order;
    Step 3  insert each remaining job, in that order, at the position that
            lowers WCmax most -- the insertion of NEH, unchanged.
    """
    n = len(a)
    if n != len(b) or n != len(w):
        raise ValueError("a, b, w must have the same length")

    # Step 1: sort jobs by non-increasing w_j, ties by non-increasing a_j + b_j.
    order = sorted(
        range(n),
        key=lambda j: (-w[j], -(a[j] + b[j])),
    )

    # Step 2: initialize with the first job.
    sigma: List[int] = [order[0]]

    # Step 3: insert remaining jobs one by one at their best position.
    for k in range(1, n):
        _insert_best(sigma, order[k], a, b, w)

    return sigma


def run_neh(a, b, w) -> dict:
    """The schedule and its value, as NEH.run_neh reports them."""
    order = neh(a, b, w)
    return {"obj": wcmax_of_order(order, a, b, w), "order": order}


def solve_instance(a, b, w, repeats=1):
    """
    One instance, solved by this variant; the contract of NEH.solve_instance.

    Returns the value of the best schedule found, the CPU time that took, `None`
    in place of a proof of optimality, a heuristic proving nothing about it, and
    the reference value LB of the instance, which is the denominator of the gap
    this method is read on.  The rule is deterministic, so `repeats` > 1 changes
    nothing but the timing.
    """
    best = float("inf")
    best_order = None
    total = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        order = neh(a, b, w)                      # method under test
        total += time.perf_counter() - t0
        obj = wcmax_of_order(order, a, b, w)
        if obj < best:
            best, best_order = obj, order
    # the reference value of this instance: the lower bound LB of paper
    # Section 4.3, which the instance alone determines
    return (best, total / repeats, None,
            None if best_order is None
            else instance_baseline(a, b, w, best_order))


def record_instance(path, n, weights, seed, idx, total, obj, seconds,
                    K=None, proc_hi=PROC_HI, proved=None, base=None):
    """
    Append one line for a finished instance, and flush it at once.

    The line is the one NEH.record_instance writes, under this module's label,
    so that the two read side by side in the record file of a run.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("%s  %-5s n=%-4d %-6s %-7s | seed=%-7d | instance %2d/%-2d "
                 "| value %-12s | gap %9s | %-10s %9s\n"
                 % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), LABEL, n,
                    NEH.weight_label(weights, K), "[%d,%d]" % (NEH.PROC_LO, proc_hi),
                    seed, idx, total,
                    "none" if obj is None else "%.1f" % obj,
                    "-" if obj is None or base is None or base == 0
                    else "%+.2f%%" % (100.0 * (obj - base) / base),
                    NEH.STATUS.get(proved, "-"),
                    "%.2f ms" % (1000.0 * (seconds or 0.0))))


def main() -> None:  # pragma: no cover
    """One random instance, the two orders of NEH compared on it."""
    import random

    seed, n = 42, 30
    a_lo, a_hi, w_hi = 1, 40, 30

    rng = random.Random(seed)
    a = [rng.randint(a_lo, a_hi) for _ in range(n)]
    b = [rng.randint(a_lo, a_hi) for _ in range(n)]
    w = [rng.randint(1, w_hi) for _ in range(n)]

    print("seed   :", seed, "| n =", n)
    print("a      :", a)
    print("b      :", b)
    print("w      :", w)
    print()
    for name, order in (("NEH   ", NEH.neh(a, b, w)),
                        ("NEH-W ", neh(a, b, w))):
        print("%s WCmax %10.1f  order %s"
              % (name, _wcmax_fast(order, a, b, w), [j + 1 for j in order]))


if __name__ == "__main__":
    main()
