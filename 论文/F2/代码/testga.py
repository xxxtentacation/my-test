# -*- coding: utf-8 -*-
"""
The genetic algorithm of the study started from the LW rule, on the small and
the large scale.

Everything is the algorithm of ``GA.py`` -- the encoding, the three objectives
and NSGA-II survival, PMX, the block mutation, the insertion descent -- with a
single difference: Step 1 builds the initial population from the schedule of the
2-approximation (``approx2.two_approximation``, jobs in non-increasing order of
weight) instead of Johnson's schedule.  The remaining N - 1 individuals are
neighbours of it, exchanged as ``GA._johnson_population`` exchanges them.

The second difference is the stopping rule of Step 3.  ``GA.insertion_descent``
repeats until no reinsertion lowers the criterion, up to n * k rounds; Section
5.3 fixes a maximum instead, G rounds, and this variant runs with that limit.

The population size N, the generations G and the offspring lambda are the ones
the last paragraph of Section 5.3 fixes, on both scales:

    N     = min{20, max{6, ceil(n / 2)}},
    small:  G = max{1, floor((n - 5) / 5)},   lambda = max{1, floor(max{0, n - 20}^2 / 20)},
    large:  G = 1 + floor((n - 100) / 50),    lambda = max{3, floor(3 n^3 / 10^6)},

with the G of a group also the round limit of the local search of Step 3.  The
remaining arguments -- p_c, p_m and the width k of the descent -- are the ones
the driver of the group hands to the algorithm, as before.

Every group of the study is run: small K = 30 and K = 100 (sizes 10 to 55,
``run_small.py``) and large K = 30 and K = 100 (sizes 100 to 400,
``run_large.py``), with the instances and the seeds of the drivers.  The output
is the gap of this variant against the lower bound LB.

Every configuration is replicated twenty times, as in the study, and every
instance is written to the record file as it finishes, in the format of the
drivers.  Every run appends to the one file

    论文/F2/代码/记录/实例记录_testga.txt

Usage
-----
    python testga.py                        # all four groups
    python testga.py --scale small30        # one group
    python testga.py --instances 5          # five instances per configuration
    python testga.py --sizes 10 20 100      # a subset of the sizes
    python testga.py --pilot                # the eight first configurations
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import GA             # noqa: E402
import approx2        # noqa: E402
import run_large      # noqa: E402
import run_small      # noqa: E402

#: every group of the study, and the driver that fixes its settings
GROUP_DRIVER = {}
for _driver in (run_small, run_large):
    for _scale in _driver.SCALES:
        GROUP_DRIVER[_scale] = _driver
GROUPS = list(GROUP_DRIVER)

#: the name this variant is recorded under, in the records of the drivers
LABEL = "GA-LW"

#: where the records go: the folder of the scale the group belongs to, and one
#: file for every run of this variant
RECORD_DIR = HERE / "记录"


def record_path_of(scale):
    """The record file of a group, in the folder of its scale."""
    folder = RECORD_DIR / ("small" if GROUP_DRIVER[scale] is run_small
                           else "large")
    return folder / "实例记录_testga.txt"


def lw_population(a, b, w, N, rng):
    """Step 1 with the LW schedule in place of Johnson's."""
    sigma = approx2.two_approximation(a, b, w)
    n = len(sigma)
    pop = [sigma]
    furthest = max(1, n // 4)
    while len(pop) < N:
        neighbour = list(sigma)
        for _ in range(rng.randint(1, furthest)):
            t = rng.randrange(n - 1)
            neighbour[t], neighbour[t + 1] = neighbour[t + 1], neighbour[t]
        pop.append(neighbour)
    return pop[:N]


def paper_rules(n, large):
    """N, G and lambda of the last paragraph of Section 5.3.

    The paragraph reads

        N = min{20, max{6, ceil(n / 2)}},
        small instances:  G = max{1, floor((n - 5) / 5)},
                          lambda = max{1, floor(max{0, n - 20}^2 / 20)},
        large instances:  G = 1 + floor((n - 100) / 50),
                          lambda = max{3, floor(3 n^3 / 10^6)},

    and its G is also the most rounds the local search of Step 3 runs, which is
    what Algorithm alg:ga, Step 3 states.  ``large`` selects the two rules; the
    small and the large group of the study are exactly the two cases named.
    """
    if large:
        return (min(20, max(6, (n + 1) // 2)),
                1 + (n - 100) // 50,
                max(3, 3 * n ** 3 // 10 ** 6))
    return (min(20, max(6, (n + 1) // 2)),
            max(1, (n - 5) // 5),
            max(1, max(0, n - 20) ** 2 // 20))


def insertion_descent(sigma, a, b, w, k, rounds):
    """Step 3 with the maximum number of rounds fixed by the caller.

    ``GA.insertion_descent`` repeats until no reinsertion lowers the criterion,
    up to n * k rounds.  Section 5.3 fixes the count instead: the loop
    terminates after G rounds or when a round yields no improvement, as
    Algorithm alg:ga, Step 3 states.  ``rounds`` is that G.
    """
    sigma = list(sigma)
    n = len(sigma)
    for _ in range(min(n * k, max(1, rounds))):
        cur = GA._wcmax_fast(sigma, a, b, w)
        best_val, best_sigma = cur, None
        for job in GA._worst_jobs(sigma, a, b, w, k):
            t = sigma.index(job)
            rest = sigma[:t] + sigma[t + 1:]
            for r in range(n):
                if r == t:
                    continue
                cand = rest[:r] + [job] + rest[r:]
                val = GA._wcmax_fast(cand, a, b, w)
                if val < best_val:
                    best_val, best_sigma = val, cand
        if best_sigma is None:
            return sigma
        sigma = best_sigma
    return sigma


def ga(a, b, w, rounds=None, **kwargs):
    """``GA.ga`` with the LW initial population and the Step 3 round limit."""
    saved_pop = GA._initial_population
    saved_descent = GA.insertion_descent
    if rounds is None:
        rounds = kwargs.get("G", 1)

    def capped(sigma, a, b, w, k):
        return insertion_descent(sigma, a, b, w, k, rounds)

    GA._initial_population = lw_population
    GA.insertion_descent = capped
    try:
        return GA.ga(a, b, w, **kwargs)
    finally:
        GA._initial_population = saved_pop
        GA.insertion_descent = saved_descent


def parameters_of(driver, n):
    """The GA arguments: N, G and lambda of Section 5.3, the rest of the driver."""
    N, G, lam = paper_rules(n, driver is run_large)
    return {"N": N, "G": G, "lam": lam,
            "k": driver.descent_width_of(n),
            "pc": driver.crossover_probability_of(n),
            "pm": driver.mutation_probability_of(n)}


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


def record_line(path, line):
    """Append one line of the run to the record file, as the drivers do."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run_group(scale, args):
    """Every configuration of one group, twenty runs each; the gaps found."""
    driver = GROUP_DRIVER[scale]
    configs = configurations_of(driver, scale, args.seed)
    if args.pilot:
        configs = configs[:8]
    if args.sizes:
        keep = set(args.sizes)
        configs = [c for c in configs if c[0] in keep]

    print("=== scale %s ===" % scale, flush=True)
    record_path = record_path_of(scale)
    gaps = []
    for done, (n, cfg, seed) in enumerate(configs, 1):
        wlabel, rlabel = cfg["weight_label"], cfg["range_label"]
        data = driver.make_instances(n, cfg, args.instances, seed)
        solver_rng = random.Random("solver-%d" % seed)
        kwargs = parameters_of(driver, n)
        rounds = kwargs["G"]                       # Section 5.3: G rounds at most
        head = ("  n=%-4d %-6s %-7s | %s (seed %d)"
                % (n, wlabel, rlabel, LABEL, seed))
        print(head, flush=True)
        record_line(record_path, head)

        objs, times, group_gaps = [], [], []
        for i, (a, b, w) in enumerate(data):
            lb = GA.instance_baseline(a, b, w)
            t0 = time.perf_counter()
            order = ga(a, b, w, rounds=rounds,
                       seed=solver_rng.randrange(1 << 30), **kwargs)
            seconds = time.perf_counter() - t0
            obj = GA._wcmax_fast(order, a, b, w)
            gap = (obj - lb) / lb * 100.0
            gaps.append(gap)
            group_gaps.append(gap)
            objs.append(obj)
            times.append(seconds)
            GA.record_instance(record_path, n, cfg["weights"], seed, i + 1,
                               args.instances, obj, seconds, cfg["K"],
                               proc_hi=cfg["proc_hi"], base=lb, label=LABEL)
            print("  n=%-4d %-6s %-7s inst %d  gap %6.2f%%  time %9.1f ms"
                  % (n, wlabel, rlabel, i + 1, gap, 1000.0 * seconds),
                  flush=True)

        # The summary of the configuration, in the format the drivers write.
        summary = ("  [%2d/%2d] %-4s n=%-4d %-6s %-7s "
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
    print()
    print("  mean gap %s: %6.2f%%" % (scale, statistics.fmean(gaps)), flush=True)
    print()
    return gaps


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Gap against LB of the genetic algorithm of the study "
                    "started from the LW rule, on the small and the large scale.")
    parser.add_argument("--scale", nargs="+", choices=GROUPS, default=GROUPS,
                        help="group(s) to run (default: %s)" % ", ".join(GROUPS))
    parser.add_argument("--instances", type=int, default=20,
                        help="instances per configuration (default: 20)")
    parser.add_argument("--sizes", type=int, nargs="+", default=None,
                        help="subset of the sizes of the scale")
    parser.add_argument("--pilot", action="store_true",
                        help="a quick pass over the four smallest sizes")
    parser.add_argument("--seed", type=int, default=42,
                        help="base random seed (default: 42)")
    args = parser.parse_args(argv)

    # The per-instance records of every run, in the format of the drivers, kept
    # in one file per scale: a line per instance as it finishes, so that a run
    # which is interrupted leaves behind everything it has already solved.
    for scale in args.scale:
        path = record_path_of(scale)
        path.parent.mkdir(parents=True, exist_ok=True)
        record_line(path, "# testga %s | group %s | %d instances per configuration"
                    % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       scale, args.instances))

    print("F2 || WCmax -- the genetic algorithm started from the LW rule")
    print("  groups    : %s" % ", ".join(args.scale))
    print("  instances : %d per configuration" % args.instances)
    for scale in args.scale:
        print("  records   : %s" % record_path_of(scale))
    print(flush=True)

    all_gaps = {}
    for scale in args.scale:
        all_gaps[scale] = run_group(scale, args)

    if len(all_gaps) > 1:
        flat = [g for gaps in all_gaps.values() for g in gaps]
        print("instances : %d" % len(flat))
        print("mean gap  : %6.2f%%" % (sum(flat) / len(flat)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
