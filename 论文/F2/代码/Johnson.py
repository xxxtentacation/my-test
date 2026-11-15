# -*- coding: utf-8 -*-
"""
Johnson's rule (JS) for F2 || Cmax, run on the instances of the study.

The rule is the classical one of Johnson: the jobs with a_j <= b_j are placed
first in non-decreasing order of a_j, the remaining ones follow in non-decreasing
order of b_j.  It minimizes the makespan of a two-machine flow shop and takes
O(n log n) time; it carries no knowledge of the weights, which is what makes it
the reference an objective of the weighted makespan is read against.

The instances, the configurations and the seeds are the ones of the small and
the large scale, read from the scripts that define them -- ``run_small_k30``,
``run_small_k100``, ``run_large_k30`` and ``run_large_k100`` -- so that every
schedule here is built on the very instance of the study it is compared on.

The reference the gap is taken against is the one of the other methods: the
optimal value of the MILP model on the small scale, read from the per-instance
records, and the lower bound LB of Section 4.3 on the large scale.  The
reference of the small scale is not replaced by anything else: an instance the
records hold no model value for contributes no gap and is counted as unpaired,
which is how the small-scale driver reports it.  The rule is deterministic, so
each instance is solved once.  A line per instance is written as it finishes to
the one file this script keeps, under the label JS:

    论文/F2/代码/记录/JS/实例记录_Johnson.txt

Usage
-----
    python Johnson.py                       # all four groups
    python Johnson.py --scale large30       # one group
    python Johnson.py --instances 5         # five instances per configuration
    python Johnson.py --sizes 10 100        # a subset of the sizes
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import NEH            # noqa: E402  (the lower bound LB of Section 4.3)
import run_large_k100  # noqa: E402
import run_large_k30   # noqa: E402
import run_small_k100  # noqa: E402
import run_small_k30   # noqa: E402

#: the label the method is recorded and reported under
LABEL = "JS"

#: the base folder of the records, and the one this script keeps to itself,
#: named by the abbreviation of the method, so that its data is maintained on
#: its own and no other script writes into it
RECORD_DIR = HERE / "记录"
JS_DIR = RECORD_DIR / "JS"

#: every group of the study, and the script that defines its configurations
GROUP_DRIVER = {
    "small30": run_small_k30,
    "small100": run_small_k100,
    "large30": run_large_k30,
    "large100": run_large_k100,
}
GROUPS = list(GROUP_DRIVER)

#: the script whose per-instance records hold the MILP values of the small scale
SMALL_DRIVER = run_small_k30


def johnson(a: Sequence[float], b: Sequence[float]) -> List[int]:
    """
    Johnson's rule: the schedule that minimizes the makespan.

    The jobs with a_j <= b_j are placed first, in non-decreasing order of a_j;
    the remaining ones follow in non-decreasing order of b_j.  The rule is
    O(n log n) and does not look at the weights.
    """
    n = len(a)
    if n != len(b):
        raise ValueError("a and b must have the same length")
    early = sorted((j for j in range(n) if a[j] <= b[j]), key=lambda j: a[j])
    late = sorted((j for j in range(n) if a[j] > b[j]), key=lambda j: b[j],
                  reverse=True)
    return early + late


def wcmax_of_order(order: Sequence[int], a: Sequence[float],
                   b: Sequence[float], w: Sequence[float]) -> float:
    """The weighted makespan of `order`, in one forward pass over the machines."""
    c1 = c2 = 0.0
    wc = 0.0
    for j in order:
        c1 += a[j]
        c2 = max(c1, c2) + b[j]
        wc = max(wc, w[j] * c2)
    return wc


def solve_instance(a, b, w, repeats=1):
    """
    One instance, solved by Johnson's rule.

    Returns the value of the schedule, the CPU time that took, `None` in place
    of a proof of optimality -- the rule minimizes the makespan, not the
    criterion, and proves nothing about the latter -- and the reference value LB
    of the instance, which the instance alone determines.  The rule is
    deterministic, so `repeats` > 1 changes nothing but the timing.
    """
    best = float("inf")
    best_order = None
    total = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        order = johnson(a, b)
        total += time.perf_counter() - t0
        obj = wcmax_of_order(order, a, b, w)
        if obj < best:
            best, best_order = obj, order
    return (best, total / repeats, None,
            None if best_order is None
            else NEH.instance_baseline(a, b, w, best_order))


def record_instance(path, n, weights, seed, idx, total, obj, seconds,
                    K=None, proc_hi=10, proved=None, base=None):
    """Append one line for a finished instance, in the format of the drivers."""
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


def record_line(path, line):
    """Append one line of the run to a record file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def milp_values():
    """
    The values of the model on the small scale, read from the records.

    Returns a dict (n, proc_hi, seed, instance) -> value, taken from the
    per-instance records the earlier runs of the small scale left in 记录/ and
    in 记录/small/.  Oldest first, so that where two of them hold an instance
    the newer value wins.  Nothing is written.
    """
    values = {}
    paths = list(RECORD_DIR.glob("实例记录_small*.txt"))
    paths += list((RECORD_DIR / "small").glob("实例记录_*.txt"))
    paths = sorted(paths, key=lambda p: p.stat().st_mtime)
    for path in paths:
        for key, row in SMALL_DRIVER.parse_record(path).items():
            method, n, proc_hi, seed, idx = key
            if method == "milp" and row[0] is not None:
                values[(n, proc_hi, seed, idx)] = row[0]
    return values


def configurations_of(driver, scale, base_seed):
    """The configurations of a group as (n, config, seed) triples."""
    out = []
    for conf in driver.SCALES[scale]["configs"]:
        if driver in (run_small_k30, run_small_k100):     # (n, K, range)
            n, K, proc_hi = conf
            cfg = driver.config_of(n, K, proc_hi)
            seed = driver.seed_of(n, K, proc_hi, base_seed)
        else:                                             # (n, weight setting, range)
            n, weights, rng_label = conf
            cfg = driver.config_of(n, weights, rng_label)
            seed = driver.seed_of(n, weights, rng_label, base_seed)
        out.append((n, cfg, seed))
    return out


def record_path_of(scale):
    """The record file of this script: one file, in the folder of the method."""
    return JS_DIR / "实例记录_Johnson.txt"


def run_group(scale, args, model):
    """Every configuration of one group, one run per instance; the gaps found."""
    driver = GROUP_DRIVER[scale]
    configs = configurations_of(driver, scale, args.seed)
    if args.sizes:
        keep = set(args.sizes)
        configs = [c for c in configs if c[0] in keep]

    path = record_path_of(scale)
    record_line(path, "# Johnson %s | group %s | %d instances per configuration"
                % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                   scale, args.instances))

    print("=== scale %s ===" % scale, flush=True)
    gaps, unpaired_total = [], 0
    for done, (n, cfg, seed) in enumerate(configs, 1):
        wlabel, rlabel = cfg["weight_label"], cfg["range_label"]
        data = driver.make_instances(n, cfg, args.instances, seed)
        head = ("  n=%-4d %-6s %-7s | %s (seed %d)"
                % (n, wlabel, rlabel, LABEL, seed))
        print(head, flush=True)
        record_line(path, head)

        group_gaps, objs, times, unpaired = [], [], [], 0
        for i, (a, b, w) in enumerate(data):
            # The reference of an instance: on the small scale the optimal
            # value of the model, read from the records, and on the large one
            # the lower bound LB of paper Section 4.3, which the instance alone
            # determines.  The model value is not replaced by anything else: an
            # instance the records hold no value for contributes no gap and is
            # counted as unpaired, as on the small scale the driver reports it.
            if scale.startswith("small"):
                base = model.get((n, cfg["proc_hi"], seed, i + 1))
            else:
                base = NEH.instance_baseline(a, b, w)
            t0 = time.perf_counter()
            order = johnson(a, b)
            seconds = time.perf_counter() - t0
            obj = wcmax_of_order(order, a, b, w)
            if base is None:
                unpaired += 1
                shown = "    --"
            else:
                gap = (obj - base) / base * 100.0
                gaps.append(gap)
                group_gaps.append(gap)
                shown = "%6.2f%%" % gap
            objs.append(obj)
            times.append(seconds)
            record_instance(path, n, cfg["weights"], seed, i + 1,
                            args.instances, obj, seconds, cfg["K"],
                            proc_hi=cfg["proc_hi"], base=base)
            print("  n=%-4d %-6s %-7s inst %d  gap %s  time %9.4f ms"
                  % (n, wlabel, rlabel, i + 1, shown, 1000.0 * seconds),
                  flush=True)

        unpaired_total += unpaired
        stat_gap = ("%+8.3f%% (%+8.3f%%, %+9.3f%%)"
                    % (statistics.fmean(group_gaps), min(group_gaps),
                       max(group_gaps)) if group_gaps else "       -- (      --,        --)")
        summary = ("  [%2d/%2d] %-5s n=%-4d %-6s %-7s "
                   "| gap %s "
                   "| obj %9.1f (%8.1f, %9.1f) "
                   "| time %9.4f ms (%8.4f, %10.4f) | unpaired %d"
                   % (done, len(configs), LABEL, n, wlabel, rlabel, stat_gap,
                      statistics.fmean(objs), min(objs), max(objs),
                      1000.0 * statistics.fmean(times),
                      1000.0 * min(times), 1000.0 * max(times), unpaired))
        print(summary, flush=True)
        record_line(path, summary)

    if unpaired_total:
        print("  (%d instances have no model value in the records: their gap is "
              "left unpaired)" % unpaired_total, flush=True)
    print()
    if gaps:
        print("  mean gap %s: %6.2f%%" % (scale, statistics.fmean(gaps)),
              flush=True)
    else:
        print("  mean gap %s: --" % scale, flush=True)
    print()
    return gaps


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Johnson's rule on the instances and seeds of the study, "
                    "against MILP (small) and LB (large).")
    parser.add_argument("--scale", nargs="+", choices=GROUPS, default=GROUPS,
                        help="group(s) to run (default: %s)" % ", ".join(GROUPS))
    parser.add_argument("--instances", type=int, default=20,
                        help="instances per configuration (default: 20)")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="subset of the sizes of the scale")
    parser.add_argument("--seed", type=int, default=42,
                        help="base random seed (default: 42)")
    args = parser.parse_args(argv)

    model = milp_values()

    print("F2 || WCmax -- Johnson's rule (JS)")
    print("  groups    : %s" % ", ".join(args.scale))
    print("  instances : %d per configuration" % args.instances)
    print("  records   : %s" % RECORD_DIR)
    print("  reference : model value read from the records of the small scale, "
          "LB on the large one")
    print(flush=True)

    all_gaps = {}
    for scale in args.scale:
        all_gaps[scale] = run_group(scale, args, model)

    if len(all_gaps) > 1:
        flat = [g for gaps in all_gaps.values() for g in gaps]
        print("instances : %d" % len(flat))
        if flat:
            print("mean gap  : %6.2f%%" % statistics.fmean(flat))
        else:
            print("mean gap  : --")
    return 0


if __name__ == "__main__":
    sys.exit(main())
