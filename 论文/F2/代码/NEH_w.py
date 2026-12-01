# -*- coding: utf-8 -*-
"""
The NEH variant of paper Section 5.2 that orders the jobs by weight (NEH-W),
run on the configurations of the study -- method and driver in one file.

NEH inserts the jobs one at a time, each at the position that lowers WCmax
most, the jobs entering the schedule in non-increasing order of a_j + b_j.
This variant keeps the insertion step and changes only the order the jobs enter
it: non-increasing w_j first, ties broken by non-increasing a_j + b_j.  The
heaviest jobs therefore enter the schedule first and are placed where they are
least costly, and among the jobs of equal weight the long ones precede the
short ones.

The insertion step is NEH.py imported rather than copied, so that a change of
the one reaches both.  The module carries the same functions as NEH.py and its
own record label, so a driver could name it in place of NEH.

The configurations are the ones of Section 6.2 -- small K = 30 and K = 100
(sizes 10 to 55) and large K = 30 and K = 100 (sizes 100 to 400), twenty
instances each, drawn from the seed of the study -- read from the scripts that
define them, ``run_small_k30``, ``run_small_k100``, ``run_large_k30`` and
``run_large_k100``.  The processing times are the ones of those configs; the
weights are drawn uniformly on the same range, where the drivers of the study
draw them from a normal distribution.

The reference the gap is taken against is the one of the other methods: the
optimal value of the model on the small scale and the lower bound LB of Section
4.3 on the large scale.  The model is not run: its values are read from the
per-instance records the earlier runs of the small scale left in 记录/, which
saves the time the model would take and changes nothing else.  An instance the
records hold no value for is read against LB and counted as unread.

Nothing of the study is written: no result table of the scale, no copy in the
archive, no record file of the drivers.  The run appends only to its own files,
in a folder of its own

    论文/F2/代码/记录/nehw/small/实例记录_nehw.txt
    论文/F2/代码/记录/nehw/large/实例记录_nehw.txt

whose lines are the ones the drivers write -- the header of a configuration,
the line of each instance, the summary of the configuration -- under the label
NEH-W.  The data of this run share no file with the data of the study, so the
two can be cleared, copied or compared apart.

Usage
-----
    python NEH_w.py                      # all four groups
    python NEH_w.py --scale large30      # one group
    python NEH_w.py --instances 5        # five instances per configuration
    python NEH_w.py --sizes 10 100       # a subset of the sizes
    python NEH_w.py --pilot              # a few configurations of each group
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import NEH                 # noqa: E402
import run_large_k100      # noqa: E402
import run_large_k30       # noqa: E402
import run_small_k100      # noqa: E402
import run_small_k30       # noqa: E402
from NEH import (PROC_HI, _insert_best, _wcmax_fast, instance_baseline,
                 wcmax_of_order)

#: name of the method, used to tag the per-instance records
LABEL = "NEH-W"

#: the base folder of the records, and the one this run keeps to itself
RECORD_DIR = HERE / "记录"
NEHW_DIR = RECORD_DIR / "nehw"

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

#: instances per configuration of a full run, and of the quick test
INSTANCES = 20
PILOT_INSTANCES = 5

#: The sizes of the quick test of each scale, and the only place where they are
#: written down: its smallest and its largest instance, and one in between, so
#: that a test touches the two ends of the scale rather than one of them only.
#: Each of the three is crossed with the two processing-time ranges of the
#: group, for six configurations per group where a full run has twenty or
#: thirty-two.
PILOT_SIZES = {"small": (10, 30, 55), "large": (100, 240, 400)}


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


def record_path_of(scale):
    """
    The record file of a group, in the folder of its scale, under nehw/.

    The weights of these runs are uniform, where the records of the study are
    normal: the file name carries that, so that the two data sets are never
    written into one another's file.
    """
    folder = NEHW_DIR / ("small" if scale.startswith("small") else "large")
    return folder / "实例记录_nehw_uniform.txt"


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


def milp_values():
    """
    The values of the model on the small scale, read from the records.

    Returns a dict (n, proc_hi, seed, instance) -> value, taken from the
    per-instance records the earlier runs of the small scale left behind: the
    ones of the small folder, and those the runs of the study wrote before the
    records were kept per scale, at the root of 记录/.  The files are read
    oldest first, so that where two of them hold an instance the newer value
    wins.  Nothing is written.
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


def record_line(path, line):
    """Append one line to the file of this run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def make_instances(n, cfg, instances, seed):
    """
    The instances of one configuration, with the weights drawn uniformly.

    The processing times are drawn exactly as the driver's generator draws
    them -- a_j and b_j first, from the same stream of the same seed -- so that
    these instances differ from those of the study in the weights alone.  A
    weight is uniform on {1, ..., K} in the narrow regime, and on {1, ..., n}
    in the free one, where the study draws it from a normal distribution on
    the same range.
    """
    rng = random.Random(seed)
    out = []
    for _ in range(instances):
        a = [rng.randint(NEH.PROC_LO, cfg["proc_hi"]) for _ in range(n)]
        b = [rng.randint(NEH.PROC_LO, cfg["proc_hi"]) for _ in range(n)]
        if cfg["weights"] == "free":
            w = [rng.randint(1, n) for _ in range(n)]
        elif cfg["weights"] == "narrow":
            w = [rng.randint(1, cfg["K"]) for _ in range(n)]
        else:
            raise ValueError("unknown weight setting: %r" % (cfg["weights"],))
        out.append((a, b, w))
    return out


def run_group(scale, args, model):
    """Every configuration of one group, one run per instance; the gaps found."""
    driver = GROUP_DRIVER[scale]
    configs = configurations_of(driver, scale, args.seed)
    if args.pilot:
        keep = set(PILOT_SIZES["small" if scale.startswith("small")
                              else "large"])
        configs = [c for c in configs if c[0] in keep]
    if args.sizes:
        keep = set(args.sizes)
        configs = [c for c in configs if c[0] in keep]

    print("=== scale %s ===" % scale, flush=True)
    record_path = record_path_of(scale)
    gaps, unread = [], 0
    for done, (n, cfg, seed) in enumerate(configs, 1):
        wlabel, rlabel = cfg["weight_label"], cfg["range_label"]
        data = make_instances(n, cfg, args.instances, seed)
        head = ("  n=%-4d %-6s %-7s | %s (seed %d)"
                % (n, wlabel, rlabel, LABEL, seed))
        print(head, flush=True)
        record_line(record_path, head)

        objs, times, group_gaps = [], [], []
        for i, (a, b, w) in enumerate(data):
            # The model values the records hold are the optima of the instances
            # of the study, whose weights are normal: with the weights here
            # drawn uniformly they no longer describe this instance, so the
            # reference is the lower bound LB alone.
            base = instance_baseline(a, b, w)
            unread += 1
            t0 = time.perf_counter()
            order = neh(a, b, w)
            seconds = time.perf_counter() - t0
            obj = wcmax_of_order(order, a, b, w)
            gap = (obj - base) / base * 100.0
            gaps.append(gap)
            group_gaps.append(gap)
            objs.append(obj)
            times.append(seconds)
            record_instance(record_path, n, cfg["weights"], seed,
                            i + 1, args.instances, obj, seconds, cfg["K"],
                            proc_hi=cfg["proc_hi"], base=base)
            print("  n=%-4d %-6s %-7s inst %d  gap %6.2f%%  time %9.1f ms"
                  % (n, wlabel, rlabel, i + 1, gap, 1000.0 * seconds),
                  flush=True)

        # The summary of the configuration.
        summary = ("  [%2d/%2d] %-5s n=%-4d %-6s %-7s "
                   "| gap %+8.3f%% (%+8.3f%%, %+9.3f%%) "
                   "| obj %9.1f (%8.1f, %9.1f) "
                   "| time %9.2f ms (%8.2f, %10.2f) | unpaired %d"
                   % (done, len(configs), LABEL, n, wlabel, rlabel,
                      statistics.fmean(group_gaps), min(group_gaps),
                      max(group_gaps), statistics.fmean(objs), min(objs),
                      max(objs), 1000.0 * statistics.fmean(times),
                      1000.0 * min(times), 1000.0 * max(times), 0))
        print(summary, flush=True)
        record_line(record_path, summary)
    if unread:
        print("  (%d instances had no value in the records: the gap of those "
              "is taken against LB)" % unread, flush=True)
    print()
    print("  mean gap %s: %6.2f%%" % (scale, statistics.fmean(gaps)), flush=True)
    print()
    return gaps


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="The NEH variant ordered by weight, on the configurations "
                    "of the study, written to a file of its own.")
    parser.add_argument("--scale", nargs="+", choices=GROUPS, default=GROUPS,
                        help="group(s) to run (default: %s)" % ", ".join(GROUPS))
    parser.add_argument("--instances", type=int, default=None,
                        help="instances per configuration (default: %d, or %d "
                             "with --pilot)" % (INSTANCES, PILOT_INSTANCES))
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="subset of the sizes of the scale")
    parser.add_argument("--pilot", action="store_true",
                        help="a quick test: the sizes %s on the small scale and "
                             "%s on the large one, with %d instances per "
                             "configuration"
                             % (PILOT_SIZES["small"], PILOT_SIZES["large"],
                                PILOT_INSTANCES))
    parser.add_argument("--seed", type=int, default=42,
                        help="base random seed (default: 42)")
    args = parser.parse_args(argv)
    if args.instances is None:
        args.instances = PILOT_INSTANCES if args.pilot else INSTANCES

    for scale in args.scale:
        path = record_path_of(scale)
        path.parent.mkdir(parents=True, exist_ok=True)
        record_line(path, "# NEH_w %s | group %s | %d instances per configuration"
                    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       scale, args.instances))

    model = milp_values()

    print("F2 || WCmax -- the NEH variant ordered by weight")
    print("  groups    : %s" % ", ".join(args.scale))
    print("  instances : %d per configuration" % args.instances)
    for scale in args.scale:
        print("  records   : %s" % record_path_of(scale))
    print("  reference : model value read from the records of the small scale, "
          "LB on the large one")
    print(flush=True)

    all_gaps = {}
    for scale in args.scale:
        all_gaps[scale] = run_group(scale, args, model)

    if len(all_gaps) > 1:
        flat = [g for gaps in all_gaps.values() for g in gaps]
        print("instances : %d" % len(flat))
        print("mean gap  : %6.2f%%" % statistics.fmean(flat))
    return 0


if __name__ == "__main__":
    sys.exit(main())
