# -*- coding: utf-8 -*-
"""
The NEH variant that orders the jobs by weight, on the configurations of the
study, written to a results file of its own.

The configurations are the ones of Section 6.2 -- small K = 30 and K = 100
(sizes 10 to 55) and large K = 30 and K = 100 (sizes 100 to 400), twenty
instances each, drawn from the seed of the study -- so the schedules here are
built on the very instances the tables of Section 6.2 are read on.

The reference the gap is taken against is the one of the other methods: the
optimal value of the model on the small scale and the lower bound LB of Section
4.3 on the large scale.  The model is not run: its values are read from the
per-instance records the earlier runs of the small scale left in 记录/, which
saves the time the model would take and changes nothing else.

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
    python run_nehw.py                      # all four groups
    python run_nehw.py --scale large30      # one group
    python run_nehw.py --instances 5        # five instances per configuration
    python run_nehw.py --sizes 10 100       # a subset of the sizes
    python run_nehw.py --pilot              # a few configurations of each group
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import NEH_w          # noqa: E402
import run_large      # noqa: E402
import run_small      # noqa: E402

#: every group of the study, and the driver whose settings it is read at
GROUP_DRIVER = {}
for _driver in (run_small, run_large):
    for _scale in _driver.SCALES:
        GROUP_DRIVER[_scale] = _driver
GROUPS = list(GROUP_DRIVER)

#: the label this method is written under
LABEL = NEH_w.LABEL

#: the records of the study: read here, never written
RECORD_DIR = HERE / "记录"

#: the folder of this run, kept apart from the records of the study
NEHW_DIR = RECORD_DIR / "nehw"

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


def record_path_of(scale):
    """The record file of a group, in the folder of its scale, under nehw/."""
    folder = NEHW_DIR / ("small" if GROUP_DRIVER[scale] is run_small
                         else "large")
    return folder / "实例记录_nehw.txt"


def configurations_of(driver, scale, base_seed):
    """The configurations of a group as (n, config, seed) triples."""
    out = []
    for conf in driver.SCALES[scale]["configs"]:
        if driver is run_small:                       # (n, K, range)
            n, K, proc_hi = conf
            cfg = driver.config_of(n, K, proc_hi)
            seed = driver.seed_of(n, K, proc_hi, base_seed)
        else:                                         # (n, weight setting, range)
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
        for key, row in run_small.parse_record(path).items():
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


def run_group(scale, args, model):
    """Every configuration of one group, one run per instance; the gaps found."""
    driver = GROUP_DRIVER[scale]
    configs = configurations_of(driver, scale, args.seed)
    if args.pilot:
        keep = set(PILOT_SIZES["small" if driver is run_small else "large"])
        configs = [c for c in configs if c[0] in keep]
    if args.sizes:
        keep = set(args.sizes)
        configs = [c for c in configs if c[0] in keep]

    print("=== scale %s ===" % scale, flush=True)
    record_path = record_path_of(scale)
    gaps, unread = [], 0
    for done, (n, cfg, seed) in enumerate(configs, 1):
        wlabel, rlabel = cfg["weight_label"], cfg["range_label"]
        data = driver.make_instances(n, cfg, args.instances, seed)
        head = ("  n=%-4d %-6s %-7s | %s (seed %d)"
                % (n, wlabel, rlabel, LABEL, seed))
        print(head, flush=True)
        record_line(record_path, head)

        objs, times, group_gaps = [], [], []
        for i, (a, b, w) in enumerate(data):
            # The reference of the instance: the value of the model where the
            # records hold one, the lower bound LB everywhere else.
            base = model.get((n, cfg["proc_hi"], seed, i + 1))
            if base is None:
                base = NEH_w.instance_baseline(a, b, w)
                unread += 1
            t0 = time.perf_counter()
            order = NEH_w.neh(a, b, w)
            seconds = time.perf_counter() - t0
            obj = NEH_w.wcmax_of_order(order, a, b, w)
            gap = (obj - base) / base * 100.0
            gaps.append(gap)
            group_gaps.append(gap)
            objs.append(obj)
            times.append(seconds)
            NEH_w.record_instance(record_path, n, cfg["weights"], seed,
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
        record_line(path, "# run_nehw %s | group %s | %d instances per configuration"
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
