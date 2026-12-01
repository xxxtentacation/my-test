# -*- coding: utf-8 -*-
"""
Driver for the set of instances the dynamic program is reported on, paper
Section 6, with the dynamic program itself in the same file.

The file holds the two groups the exact method is reported on, the driver that
runs them, and the dynamic program below: the algorithm, its instance
generation and its benchmark are all here, so the script needs no module of its
own for the method it runs.  The other groups of the study are run by scripts of
their own, so a group can be run, interrupted and repeated without touching any
other.

The script follows the design of paper Section 6.1 rather than inventing its
own:

* **Instances.**  Two groups, each crossing a ladder of instance sizes with the
  two processing-time ranges [1,40] and [1,80] of the other two groups, so that
  the three groups of the study share them.  The weights of a group are drawn
  from a geometric ladder, so that the weight classes are decades apart: the
  first group uses the two values {1, 10} at 80 and 100 jobs, and the second the
  three values {1, 10, 100} at 15, 25 and 35 jobs.  The state space of the exact
  method grows exponentially in the number of distinct weights, which is why the
  ladder of the larger sizes carries two values and the one of the smaller sizes
  three.  The ten configurations are each replicated 20 times, for the 200
  instances of the two groups.

* **Methods.**  The dynamic program of the paper alone.  Its running time
  O(n K V^(3K-3)) grows so fast in the number K of distinct weights that the
  sizes the other algorithms are read at are out of its reach, so it is not
  compared with them and is reported on a set of its own.  Being exact, it is read
  on the number of instances whose optimum it establishes and on its running
  time, rather than on a gap.

* **Parameters.**  Those of paper Section 6: processing times drawn from the
  discrete normal on {1, ..., 40} and {1, ..., 80}, and a time limit of 600 s,
  which bounds the state space an instance may build rather than the search
  itself.

* **Optimum count.**  Once the method has run on a configuration, the count of
  instances whose optimum it established is what the two tables of the dynamic
  program report, together with the mean, the smallest and the largest objective
  value of the configuration and the same three of its running time.  A method
  that establishes no optimum at all in a configuration is marked "none".

* **Record.**  The record file is written instance by instance, so an interrupted
  run leaves behind every instance it has already solved.  Every run starts a
  file of its own and runs the whole group, in the order of paper Section 6.2.

* **Seed.**  The seed of a configuration depends only on (n, K, range), which is
  the rule the earlier study used as well, so a configuration is run on the very
  instances it was run on then.

* **Output.**  The run is reported line by line as it happens: one line per
  instance, carrying the value found, whether the method closed the instance, the
  running time of that instance and the time elapsed since the method started on
  the configuration, and one line per configuration once it has run.  stdout is
  put in line-buffered mode, so the same holds when the output is redirected to a
  file.

Everything the run produces is written into the folder of the dynamic program,
each file named with the date and the groups of the run, so that running the
script again never overwrites the results of an earlier run::

    论文/F2/代码/记录/DP/结果_<groups>_<date>.txt           <- the results of the run
    论文/F2/代码/记录/DP/实例记录_<groups>_<date>.txt       <- one line per instance, live
    论文/F2/代码/run_dp.py                            <- this script, and the DP it runs

Usage
-----
    python run_dp.py                                # the whole group
    python run_dp.py --list                         # what would be run
    python run_dp.py --instances 2                  # a quick check
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent
#: the folder this script keeps to itself: the results of a run and its
#: per-instance record both go here, each named with the date of the run, so
#: that no run overwrites the files of another and no script writes into the
#: folder of another
RECORD_DIR = HERE / "记录"
OUT_DIR = RECORD_DIR / "DP"

#: The two groups of the dynamic program, and the only place where their weight
#: values and instance sizes are written down.  The weights of a group are the
#: geometric ladder {1, 10, ..., 10^(K-1)} of K values -- {1, 10} in the first
#: group and {1, 10, 100} in the second -- so that the weight classes are
#: decades apart.  The state space of the exact method grows exponentially in
#: the number of distinct weights, which is why the ladder of the larger sizes
#: carries two values and the one of the smaller sizes three.
DP_GROUPS = {
    "dp1": {"weights": (1, 10), "sizes": (80, 100)},
    "dp2": {"weights": (1, 10, 100), "sizes": (15, 25, 35)},
}

#: the processing-time ranges of the groups, by the upper end of the discrete
#: range on the integers of which both processing times are drawn; they are the
#: two the other groups of the study use, and are crossed with the sizes
RANGES = (40, 80)

#: The configurations of the two groups, and the only place where they are
#: written down: the two instance sizes of the first group crossed with its two
#: processing-time ranges, and the three sizes of the second likewise, for four
#: and six configurations.  20 instances each, for the 10 configurations and 200
#: instances of the two groups.  "configs" holds one (n, K, processing-time
#: range) triple per
#: configuration, K being the number of weight values of the group; "instances"
#: is the replication count; "methods" the method the group is reported on; and
#: "baseline" is None, the dynamic program being exact and read on the number of
#: instances it settles rather than on a gap against a reference value.
SCALES = {
    group: {
        "instances": 20,
        "methods": ("dp",),
        "baseline": None,
        "configs": tuple((n, len(spec["weights"]), proc_hi)
                         for n in spec["sizes"]
                         for proc_hi in RANGES),
    }
    for group, spec in DP_GROUPS.items()
}


# ---------------------------------------------------------------------------
# runners: one thin adapter per algorithm, each calling that module's benchmark
# ---------------------------------------------------------------------------

def _run_dp(n, cfg, instances, seed, opts, progress=None, first=1):
    return benchmark(n=n, K=cfg["K"], instances=instances, seed=seed, first=first,
                     weights=cfg["weights"], geometric=cfg["geometric"],
                     proc_hi=cfg["proc_hi"],
                     time_limit=opts.time_limit, progress=progress,
                     log_path=getattr(opts, "record_path", None))


#: output order of the methods, and the runner of each: the group is reported on
#: the dynamic program alone
METHODS = {
    "dp":      ("DP",       _run_dp),
}
#: the groups run when none is named: this file runs both of its groups
DEFAULT_SCALES = list(SCALES)


# ---------------------------------------------------------------------------
# experiment driver
# ---------------------------------------------------------------------------

def method_of_label(label):
    """The method a label of a record file belongs to, or None."""
    for name, (lab, _runner) in METHODS.items():
        if label == lab:
            return name
    return None


def parse_record(path):
    """
    The per-instance rows of a record file of an earlier run.

    Returns a dict (method, n, K, proc_hi, seed, instance) -> (value, seconds,
    proved, line, instances), the line being the one the file holds, so that a
    resumed run carries it into its own record word for word.  A file that cannot
    be read gives no rows, and a line that does not parse is skipped: the resume
    is then simply the rows the file was legible enough to give.
    """
    rows = {}
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        print("cannot read the record file %s: nothing is resumed" % path,
              file=sys.stderr)
        return rows
    for line in text.splitlines():
        if line.count("|") != 5 or "instance" not in line:
            continue                      # a header, a summary or a blank
        head, seed, inst, value, _gap, tail = [p.strip()
                                              for p in line.split("|")]
        tok = head.split()
        if len(tok) < 6 or not tok[3].startswith("n=") \
                or not tok[4].startswith("K="):
            continue
        method = method_of_label(tok[2])
        rlabel = tok[5]
        if method is None or not rlabel.startswith("[1,"):
            continue
        try:
            done = int(inst.split("/")[0].split()[-1])
            total = int(inst.split("/")[1])
            obj = value.split(" ", 1)[1].strip()
        except (IndexError, ValueError):
            continue
        words = tail.split()
        proved = {"optimal": True, "time limit": False, "-": None}.get(
            " ".join(words[:-2]) if len(words) > 2
            else (words[0] if words else "-"))
        # The running time of a line is read in the unit it carries.
        time_units = None
        for token in reversed(words):
            if token in ("s", "ms"):
                time_units = token
                break
        seconds = float(words[-2]) if len(words) >= 2 else 0.0
        if time_units == "ms":
            seconds /= 1000.0
        rows[(method, int(tok[3].split("=")[1]), int(tok[4].split("=")[1]),
              int(rlabel.split(",")[1].rstrip("]")),
              int(seed.split("=")[1]), done)] = (
            None if obj == "none" else float(obj),
            seconds, proved, line, total, str(path))
    return rows


def _result_of(objs, times):
    """The dict the runner returns, built from the values of the instances."""
    vals = [o for o in objs if o is not None]
    secs = [t for t in times if t is not None]
    return {
        "objs": objs,
        "times": times,
        "mean_time": statistics.fmean(secs) if secs else float("nan"),
        "solved": len(vals),
        "failed": sum(1 for o in objs if o is None),
        "mean_obj": statistics.fmean(vals) if vals else float("nan"),
        "best_obj": min(vals) if vals else float("nan"),
    }


def config_of(n, K, proc_hi):
    """
    The arguments of one configuration, and the labels its row is written with.

    K is the number of weights the instance may take, drawn from the geometric
    ladder {1, 10, ..., 10^(K-1)} -- the rule of paper Section 6.1 for these
    groups, where the weight classes are decades apart and the exact method stays
    within reach -- and proc_hi the upper end of the range the processing times
    are drawn from.  The row is labelled with the values themselves, so that the
    tables read {1,10} and {1,10,100} rather than the count of them.
    """
    return {
        "K": K,
        "weights": "narrow",
        "geometric": True,
        "proc_hi": proc_hi,
        "weight_label": "W={%s}" % ",".join(str(10 ** i) for i in range(K)),
        "range_label": "[1,%d]" % proc_hi,
    }


def seed_of(n, K, proc_hi, base):
    """Seed of a configuration; depends only on its settings, never on the method."""
    return base + 1000 * n + 100 * K + proc_hi


def _hms(seconds):
    """Seconds as h:mm:ss, or m:ss below an hour."""
    seconds = int(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return ("%d:%02d:%02d" % (h, m, s)) if h else ("%d:%02d" % (m, s))


#: what the per-instance line says about optimality: True when the method closed
#: the instance, False when it ran into the time limit, None when the method is a
#: heuristic and proves nothing
STATUS = {True: "optimal", False: "time limit", None: "-"}

#: separates one configuration from the next in the live output, so that each
#: block of instances stands apart in a long run
RULE = "-" * 100


def _record(path, line):
    """
    Append one line of the live output to the record file of the run.

    The file then reads as the terminal did: the header of a configuration, the
    line of each of its instances -- written by the algorithm itself, with the
    seed and without the elapsed column -- and the summary line of the
    configuration.  The line is written word for word as it is printed, so that
    the file and the terminal can be read side by side.  `path` may be None, in
    which case the run keeps no record.
    """
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _instance_reporter(label, n, weights, rlabel, stream):
    """
    One line per instance, printed as soon as that instance is done.

    A configuration can take an hour or more -- the dynamic program at the
    largest size of the group may build a state space of hours on a single
    instance -- so the driver would
    otherwise be silent for the whole of it.  The reporter carries whether the
    method closed the instance, the running time of the instance and the time
    elapsed since the method started on this configuration.  Being exact, the
    method reports no gap against a reference, so the line carries none.
    """
    started = time.perf_counter()

    def report(done, total, obj, seconds, proved=None, base=None):
        print("      %-4s n=%-4d %-12s %-7s | instance %2d/%-2d | value %-12s"
              " | %-10s %9s | elapsed %s"
              % (label, n, weights, rlabel, done, total,
                 "none" if obj is None else "%.1f" % obj,
                 STATUS.get(proved, "-"),
                 "%.2f ms" % (1000.0 * (seconds or 0.0)),
                 _hms(time.perf_counter() - started)),
              file=stream, flush=True)

    return report


def run_scale(scale, methods, args, stream=sys.stdout):
    """
    Run the method on every configuration of `scale`.

    Returns a list of records, one per configuration, each of them carrying the
    objective values and the running times of its instances, the number of them
    whose optimum the method established, and the same statistics of the two.
    """
    spec = SCALES[scale]
    instances = args.instances or spec["instances"]
    total = len(spec["configs"]) * len(methods)
    records, done = [], 0
    # The record file of the run, written by the algorithms instance by instance
    # and by this driver for the header and the summary of each configuration,
    # so that it reads as the live output did.
    record_path = getattr(args, "record_path", None)

    # The rows an earlier run left, when the caller asked to resume one: the
    # instances it already holds are taken from it instead of being solved
    # again, so that a run which stopped inside the heavy configurations is
    # continued rather than repeated.
    resumed = {}
    for path in (getattr(args, "resume", None) or ()):
        # A relative resume file is read from the folder of this script, as the
        # record file of the run is written there: a run started from another
        # working directory then resumes the same file rather than none.
        path = Path(path)
        if not path.is_absolute():
            path = HERE / path
        resumed.update(parse_record(path))
    redo = set(getattr(args, "redo", None) or ())
    held = {}
    for key in resumed:
        held[key[:5]] = held.get(key[:5], 0) + 1

    # The order of the runs follows the order of the tables of Section 6.2: the
    # configurations one after the other, every one of them run to the end.
    state = {}
    for name in methods:
        label, runner = METHODS[name]
        for K in sorted({k for _, k, _ in spec["configs"]}):
            for (n, k, proc_hi) in spec["configs"]:
                if k != K:
                    continue
                cfg = config_of(n, k, proc_hi)
                seed = seed_of(n, k, proc_hi, args.seed)
                wlabel, rlabel = cfg["weight_label"], cfg["range_label"]
                done += 1
                if done > 1:
                    print(RULE, file=stream, flush=True)   # separate the setups
                # The instances of this configuration an earlier run holds, as
                # the prefix of its instance order that run reached.
                kept = {}
                over = 0
                limit = getattr(args, "time_limit", None)
                if name not in redo:
                    for i in range(1, instances + 1):
                        row = resumed.get((name, n, k, proc_hi, seed, i))
                        if row is not None and row[4] == instances:
                            # The rule that a final running time past the limit
                            # cuts an instance short applies to the rows of the
                            # record as well: such a row is read as cut short,
                            # its value dropped, so that a resumed run and a
                            # fresh one count the limit the same way.
                            if (limit is not None and row[1] is not None
                                    and row[1] > limit):
                                over += 1
                                row = (None, None, False, row[3], row[4], row[5])
                            kept[i] = row
                first = 0
                while first + 1 in kept:
                    first += 1
                note = (" | %d past the %g s limit, counted as cut short"
                        % (over, limit) if over else "")
                head = ("  n=%-4d %-12s %-7s | %s (seed %d)%s"
                        % (n, wlabel, rlabel, label, seed, note))
                if first >= instances:
                    print(head + " | resumed %d/%d" % (first, instances),
                          file=stream, flush=True)
                    res = _result_of(
                        [kept[i][0] for i in range(1, instances + 1)],
                        [kept[i][1] for i in range(1, instances + 1)])
                else:
                    if first:
                        print(head + " | resumed %d/%d" % (first, instances),
                              file=stream, flush=True)
                    else:
                        print(head, file=stream, flush=True)
                    _record(record_path, head)
                    fresh = runner(n, cfg, instances, seed, args,
                                   _instance_reporter(label, n, wlabel, rlabel,
                                                      stream),
                                   first=first + 1)
                    res = _result_of(
                        [kept[i][0] for i in range(1, first + 1)]
                        + list(fresh["objs"]),
                        [kept[i][1] for i in range(1, first + 1)]
                        + list(fresh["times"]))
                res["optimal"] = res["solved"]
                state[(name, n, k, proc_hi)] = res

                missing = sum(1 for o in res["objs"] if o is None)
                # The instances the method established the optimum of, which is
                # what the two tables of the dynamic program report: every
                # instance it finished within the time limit is one it settled.
                opt = res.get("optimal", res.get("solved", 0))
                # The objective values and the running times of the
                # configuration, by their smallest, their mean and their largest.
                vals = [o for o in res["objs"] if o is not None]
                secs = [t for t in res["times"] if t is not None]
                stat_obj = ((statistics.fmean(vals), min(vals), max(vals))
                            if vals else None)
                stat_time = ((statistics.fmean(secs), min(secs), max(secs))
                             if secs else None)
                rec = {
                    "algo": name,
                    "label": label,
                    "n": n,
                    "K": k,
                    "weights": wlabel,
                    "proc_hi": proc_hi,
                    "range": rlabel,
                    "instances": instances,
                    "missing": missing,
                    "opt": opt,
                    "obj": stat_obj,
                    "time": stat_time,
                    "mean_time": res["mean_time"],
                    # the raw per-instance values, so that the file still holds
                    # the run after the driver has moved on: another reading of
                    # it can then be applied without repeating the run
                    "objs": res["objs"],
                    "times": res["times"],
                }
                records.append(rec)
                o_mean, o_min, o_max = stat_obj or (float("nan"),) * 3
                t_mean, t_min, t_max = stat_time or (float("nan"),) * 3
                # The summary line of the configuration, written to the record
                # file as it is printed, so that the file carries the totals of
                # every group of instances as well as the instances themselves.
                summary = ("  [%2d/%2d] %-4s n=%-4d %-12s %-7s | opt %-7s |"
                           " obj %9.1f (%8.1f, %9.1f) "
                           "| time %9.2f ms (%8.2f, %10.2f) | no value %d"
                           % (done, total, label, n, wlabel, rlabel,
                              "%d/%d" % (opt, instances) if opt else "none",
                              o_mean, o_min, o_max, 1000.0 * t_mean, 1000.0 * t_min, 1000.0 * t_max, missing))
                # The summary closes the configuration in the live output and in
                # the record file alike; a configuration an earlier run already
                # holds in full is not summarised a second time.
                if first < instances:
                    print(summary, file=stream, flush=True)
                    _record(record_path, summary)

    # The best value found on each instance, now that the method has run on it:
    # the dynamic program is exact, so that value is the optimum of the instance.
    for (n, k, proc_hi) in spec["configs"]:
        best = []
        for i in range(instances):
            vals = [state[(m, n, k, proc_hi)]["objs"][i] for m in methods
                    if (m, n, k, proc_hi) in state
                    and state[(m, n, k, proc_hi)]["objs"][i] is not None]
            best.append(min(vals) if vals else None)
        for rec in records:
            if (rec["n"], rec["K"], rec["proc_hi"]) == (n, k, proc_hi):
                rec["best_of_instance"] = best

    return records


def summarise(records):
    """Total optimality count and mean CPU time of each method, over the scale."""
    by_algo = {}
    for rec in records:
        by_algo.setdefault(rec["algo"], []).append(rec)
    out = []
    for name in METHODS:
        recs = by_algo.get(name, [])
        if not recs:
            continue
        out.append({
            "algo": name,
            "label": METHODS[name][0],
            "configurations": len(recs),
            "instances": sum(r["instances"] for r in recs),
            "opt": sum(r["opt"] for r in recs),
            "mean_time": statistics.fmean(r["mean_time"] for r in recs),
        })
    return out


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------

def _header(scales, methods, args):
    return [
        "F2 || WCmax -- computational study (paper Section 6)",
        "generated     : %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "scales        : %s" % ", ".join(scales),
        "methods       : %s" % "; ".join(
            "%s: %s" % (s, ", ".join(METHODS[m][0] for m in SCALES[s]["methods"]))
            for s in scales),
        "instances/cfg : %d" % (args.instances or 20),
        "reference     : the optimum of the instance, which the dynamic program"
        " establishes itself",
        "seed          : %d (+1000*n, + 100*K, + range)" % args.seed,
        "time limit    : %s s" % (args.time_limit if args.time_limit else "none"),
        "records       : %s" % getattr(args, "record_path", "-"),
    ]


def _scale_block(lines, scale, records, summary, args):
    spec = SCALES[scale]
    lines.append("")
    lines.append("# " + "=" * 84)
    lines.append("# scale %s  --  configurations: %s"
                 % (scale, ", ".join("n=%d/W={%s}/[1,%d]"
                                     % (n, ",".join(str(10 ** i)
                                                    for i in range(K)), proc_hi)
                                     for n, K, proc_hi in spec["configs"])))
    lines.append("# " + "=" * 84)
    lines.append("# per-configuration results")
    lines.append("# %-5s %5s %-12s %-7s %9s %8s %23s %31s"
                 % ("algo", "n", "weights", "range", "instances", "opt",
                    "objective mean (min, max)", "time(ms) mean (min, max)"))
    for r in records:
        o = r["obj"] or (float("nan"),) * 3
        t = r["time"] or (float("nan"),) * 3
        lines.append("  %-5s %5d %-12s %-7s %9d %8s"
                     " %10.1f (%8.1f, %9.1f) %12.4f (%8.4f, %10.4f)"
                     % (r["label"], r["n"], r["weights"], r["range"],
                        r["instances"],
                        "%d/%d" % (r["opt"], r["instances"]) if r["opt"] else "none",
                        o[0], o[1], o[2],
                        1000.0 * t[0], 1000.0 * t[1], 1000.0 * t[2]))
    lines.append("#")
    lines.append("# the column 'opt' counts the instances, out of those of the configuration,")
    lines.append("# whose optimum the method established: a value is the optimum of its")
    lines.append("# instance wherever the dynamic program returned one, the method being")
    lines.append("# exact.  'none' marks a configuration in which it established none.")
    lines.append("#")
    lines.append("# per-instance objective values and CPU times, in instance order")
    seen = set()
    for r in records:
        key = (r["n"], r["K"], r["range"])
        if key not in seen:            # the same for every method of the configuration
            seen.add(key)
            lines.append("  %-5s %5d %-12s %-7s best  : %s"
                         % ("-", r["n"], r["weights"], r["range"],
                            " ".join("none" if b is None else "%.1f" % b
                                     for b in r["best_of_instance"])))
        lines.append("  %-5s %5d %-12s %-7s objs  : %s"
                     % (r["label"], r["n"], r["weights"], r["range"],
                        " ".join("none" if o is None else "%.1f" % o
                                 for o in r["objs"])))
        lines.append("  %-5s %5d %-12s %-7s times : %s"
                     % (r["label"], r["n"], r["weights"], r["range"],
                        " ".join("none" if t is None else "%.4f" % (1000.0 * t)
                                 for t in r["times"])))
    lines.append("#")
    lines.append("# summary, averaged over the configurations of the scale")
    lines.append("# %-8s %14s %6s %13s"
                 % ("method", "configurations", "opt", "mean_time(ms)"))
    for s in summary:
        lines.append("  %-8s %14d %6d %13.4f"
                     % (s["label"], s["configurations"], s["opt"],
                        1000.0 * s["mean_time"]))


def write_text(path, by_scale, methods, args):
    """One file holding every scale that was run, in the order given."""
    lines = ["# " + h for h in _header(list(by_scale), methods, args)]
    for scale, (records, summary) in by_scale.items():
        _scale_block(lines, scale, records, summary, args)
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_csv(path, by_scale, methods, args):
    rows = []
    for scale, (records, _) in by_scale.items():
        for r in records:
            rows.append(dict(r, scale=scale))
    with path.open("w", newline="", encoding="utf-8") as fh:
        fh.write("# " + "; ".join(_header(list(by_scale), methods, args)) + "\n")
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Run the F2 || WCmax algorithm comparison of paper "
                    "Section 6 and record the results in a single file.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage")[-1],
    )
    p.add_argument("--scale", nargs="+", choices=sorted(SCALES), default=None,
                   help="instance scale(s); several may be given and are written "
                        "to the same file (default: %s)"
                        % ",".join(DEFAULT_SCALES))
    p.add_argument("--algos", nargs="+", default=None,
                   help="methods to run, space- or comma-separated, or 'all' "
                        "(default: the methods the paper reports at each scale, "
                        "which are listed by --list)")
    p.add_argument("--instances", type=int, default=None,
                   help="instances per configuration (default: 20, or 5 for the "
                        "pilot tests)")
    p.add_argument("--seed", type=int, default=42, help="base random seed")
    p.add_argument("--time-limit", type=float, default=600.0,
                   help="time limit in seconds for the dynamic program "
                        "(default: 600, the limit of paper Section 6)")
    p.add_argument("--resume", nargs="+", default=None, metavar="FILE",
                   help="record file(s) of an earlier run, whose instances are"
                        " taken from it instead of being solved again: an"
                        " interrupted run is continued rather than repeated, and"
                        " it writes into the first of those files")
    p.add_argument("--redo", nargs="+", default=None, metavar="METHOD",
                   help="methods whose rows are computed again rather than read"
                        " back from the resumed file (any of: %s)"
                        % ", ".join(METHODS))
    p.add_argument("--out", default=None,
                   help="results file (default: 记录/DP/结果_<scales>_<date>.txt;"
                        " a .csv suffix writes CSV)")
    p.add_argument("--list", action="store_true",
                   help="list the available methods and scales, then exit")
    return p.parse_args(argv)


def resolve_methods(spec):
    """
    The methods named on the command line, or None when the scale decides.

    None (no --algos) and "all" both mean the method the group is reported on,
    which here is the dynamic program alone.
    """
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = [spec]
    names = [t for chunk in spec for t in chunk.replace(",", " ").split() if t]
    if len(names) == 1 and names[0].lower() == "all":
        return None
    unknown = [t for t in names if t not in METHODS]
    if unknown:
        raise SystemExit("unknown method(s): %s\navailable: %s"
                         % (", ".join(unknown), ", ".join(METHODS)))
    return names


def main(argv=None):
    args = parse_args(argv)

    # The run takes hours and its output is often redirected to a file, where
    # stdout would otherwise be block-buffered and show nothing until the end,
    # so it is put into line-buffered mode: every line appears as it is printed.
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):        # older interpreters, closed pipe
        pass

    if args.list:
        print("methods:")
        for name, (label, _) in METHODS.items():
            print("  %-8s %s" % (name, label))
        for scale in DEFAULT_SCALES:
            print("scale %s:" % scale)
            print("methods:")
            for name in SCALES[scale]["methods"]:
                print("  %-8s %s" % (name, METHODS[name][0]))
            print("configurations:")
            for n, K, proc_hi in SCALES[scale]["configs"]:
                print("  n=%-4d %-14s %-7s"
                      % (n, config_of(n, K, proc_hi)["weight_label"],
                         "[1,%d]" % proc_hi))
        return

    methods = resolve_methods(args.algos)
    scales = args.scale or list(DEFAULT_SCALES)
    # Without an explicit --algos, every scale runs the methods the paper reports
    # there; with one, the same list is run at every scale.
    methods_by_scale = {s: (list(methods) if methods
                            else list(SCALES[s]["methods"])) for s in scales}
    # The per-instance records of the whole run go into one file, whose name
    # carries the scales and the time the run started.  Every method appends to
    # it as each of its instances finishes, so a run that is interrupted here
    # leaves behind everything it has already solved.  The results file is named
    # the same way, and both are kept: nothing of a run overwrites an earlier one.
    started = datetime.now()
    stamp = started.strftime("%Y-%m-%d_%H-%M-%S")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = (Path(args.out) if args.out
                else OUT_DIR / ("结果_%s_%s.txt" % ("-".join(scales), stamp)))
    # A run that resumes an earlier one writes its instances into the record of
    # that run: the record of a group, interrupted and continued, is then one
    # document rather than one file per attempt.
    if args.resume:
        first = Path(args.resume[0])
        args.record_path = first if first.is_absolute() else HERE / first
    else:
        args.record_path = OUT_DIR / ("实例记录_%s_%s.txt"
                                      % ("-".join(scales), stamp))

    print("F2 || WCmax -- computational study (paper Section 6)")
    print("  scales    : %s" % ", ".join(scales))
    for s in scales:
        print("  methods   : %-7s %s"
              % (s, ", ".join(METHODS[m][0] for m in methods_by_scale[s])))
    print("  instances : %d per configuration" % (args.instances or 20))
    print("  time limit: %s s" % args.time_limit)
    print("  output    : %s" % out_path)
    print("  records   : %s" % args.record_path)
    print(flush=True)

    by_scale = {}
    for scale in scales:
        print("=== scale %s ===" % scale)
        records = run_scale(scale, methods_by_scale[scale], args)
        if not records:
            print("  no results produced for this scale", file=sys.stderr)
            continue
        by_scale[scale] = (records, summarise(records))

    if not by_scale:
        raise SystemExit("no results produced")

    # Every run is kept under its own date: the file named by --out holds this
    # run, and nothing of an earlier run is overwritten.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".csv":
        write_csv(out_path, by_scale, methods, args)
    else:
        write_text(out_path, by_scale, methods, args)

    for scale, (_, summary) in by_scale.items():
        print()
        print("summary for %s (total opt over its configurations):" % scale)
        print("  %-8s %14s %6s %13s"
              % ("method", "configurations", "opt", "mean_time(ms)"))
        for s in summary:
            print("  %-8s %14d %6d %13.4f"
                  % (s["label"], s["configurations"], s["opt"], 1000.0 * s["mean_time"]))
    print()
    print("results written to %s" % out_path)


# ---------------------------------------------------------------------------
# The dynamic program of paper Section 4, inlined: the algorithm, its
# instance generation and its benchmark.  This is the whole of what used to be
# dp.py; nothing of the driver above depends on a module outside this file for
# the method it runs.
# ---------------------------------------------------------------------------



def johnson_sequence(a: List[float], b: List[float]) -> List[int]:
    """
    Johnson's rule for F2 || Cmax.

    Returns the list of job indices (0-based) ordered by Johnson's rule:
    jobs with a_j <= b_j are sorted by non-decreasing a_j;
    jobs with a_j >  b_j are sorted by non-increasing b_j.
    """
    n = len(a)
    if n != len(b):
        raise ValueError("a and b must have the same length")

    left = sorted(((a[j], j) for j in range(n) if a[j] <= b[j]), key=lambda x: x[0])
    right = sorted(((b[j], j) for j in range(n) if a[j] > b[j]), key=lambda x: x[0], reverse=True)

    return [j for _, j in left] + [j for _, j in right]


def block_concatenation_and_evaluation(
    A: List[float],
    B: List[float],
    C: List[float],
    L: List[float],
) -> float:
    """
    Algorithm 1: Block concatenation and evaluation.

    Parameters
    ----------
    A, B, C, L : length K
        Block aggregates as defined in the paper:
        A_i / B_i : total M1 / M2 processing time of block i
        C_i       : completion time of block i when run in isolation
        L_i       : weight of the last job of block i (0 if empty)

    Returns
    -------
    WCmax value of the schedule obtained by concatenating the K blocks.
    """
    K = len(A)
    if not (len(B) == len(C) == len(L) == K):
        raise ValueError("A, B, C, L must have the same length")

    T_A_prev = 0.0
    T_B_prev = 0.0
    wcmax = 0.0

    for i in range(K):
        T_A_i = T_A_prev + A[i]
        T_B_i = max(T_A_prev + C[i], T_B_prev + B[i])
        if L[i] > 0:
            wcmax = max(wcmax, L[i] * T_B_i)
        T_A_prev = T_A_i
        T_B_prev = T_B_i

    return wcmax


class _State:
    """Internal representation of a DP state for Algorithm 2."""

    __slots__ = ("A", "B", "C", "L", "prev", "block")

    def __init__(
        self,
        A: Tuple[float, ...],
        B: Tuple[float, ...],
        C: Tuple[float, ...],
        L: Tuple[float, ...],
        prev: "_State | None" = None,
        block: int = -1,
    ):
        self.A = A  # length K
        self.B = B  # length K
        self.C = C  # length K
        self.L = L  # length K
        self.prev = prev
        self.block = block  # block into which the current job was placed

    def key(self) -> Tuple[float, ...]:
        """Canonical key used for duplicate elimination (Merge step)."""
        return self.A + self.B + self.C + self.L

    def dominates(self, other: "_State") -> bool:
        """
        Lemma 4.2 (merge-dominance).
        self dominates other iff A/B/L are equal and C_i <= other.C_i for all i.
        """
        if self.A != other.A or self.B != other.B or self.L != other.L:
            return False
        return all(c1 <= c2 for c1, c2 in zip(self.C, other.C))

    def copy_with_job(self, idx: int, aj: float, bj: float, wj: float) -> "_State":
        """
        Place job J_idx into block i (0-based), updating only that block.
        Transition: eq:transition in the paper.
        """
        A = list(self.A)
        B = list(self.B)
        C = list(self.C)
        L = list(self.L)

        A[idx] += aj
        B[idx] += bj
        L[idx] = wj
        C[idx] = max(C[idx] + bj, A[idx] + bj)

        return _State(
            tuple(A), tuple(B), tuple(C), tuple(L),
            prev=self,
            block=idx,
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging helper
        return f"State(A={self.A}, B={self.B}, C={self.C}, L={self.L})"


def _merge(states: List[_State]) -> List[_State]:
    """
    Merge step of Algorithm 2 (Lemma 4.2).
    Group states by (A, B, L); within each group keep only the nondominated
    states (i.e. the Pareto-minimal C-vectors).
    """
    groups: dict[Tuple[float, ...], List[_State]] = {}
    for s in states:
        key = s.A + s.B + s.L
        groups.setdefault(key, []).append(s)

    merged: List[_State] = []
    for group in groups.values():
        # Keep a state s if no other state in the group has C <= s.C componentwise.
        kept: List[_State] = []
        for s in group:
            dominated = False
            new_kept = []
            for t in kept:
                if t.dominates(s):
                    dominated = True
                    new_kept.append(t)
                elif not s.dominates(t):
                    new_kept.append(t)
            if not dominated:
                kept = new_kept + [s]
        merged.extend(kept)

    return merged


def solve_dp(a: List[float], b: List[float], w: List[float],
             time_limit: float | None = None) -> dict:
    """
    Algorithm 2: DP for F2 || WCmax.

    Parameters
    ----------
    a, b, w : length n
        Processing times on M1 / M2 and job weights.
    time_limit : float, optional
        Wall-clock limit in seconds, checked once per job.  When it is exceeded
        the function raises TimeoutError instead of returning; the benchmark
        harness uses this to flag instances the DP cannot finish, so that the
        reported mean covers only the instances actually solved.  The check
        runs between jobs, so a job already under way can end past the limit;
        the harness counts such an instance as cut short as well.

    Returns
    -------
    dict with keys
        obj       : optimal WCmax value
        blocks    : list of lists; blocks[i] contains 0-based job indices in block i,
                    ordered by Johnson's rule within the block
        order     : final concatenated permutation (0-based job indices)
        wcmax     : same as obj
    """
    n = len(a)
    if n != len(b) or n != len(w):
        raise ValueError("a, b, w must have the same length")

    # --- preprocessing: Johnson order and distinct weights / blocks ---
    johnson = johnson_sequence(a, b)
    distinct_weights = sorted({w[j] for j in johnson}, reverse=True)
    K = len(distinct_weights)
    W = list(distinct_weights)  # W[0] > W[1] > ... > W[K-1]

    # Map weight -> block index (0-based)
    weight_to_block = {wt: idx for idx, wt in enumerate(W)}

    # Jobs are processed in Johnson order; eligible blocks for a job are the prefix
    # of blocks whose weight >= w_j.
    #
    # Initialize: single zero state.
    zero_state = _State(
        tuple([0.0] * K),
        tuple([0.0] * K),
        tuple([0.0] * K),
        tuple([0.0] * K),
    )
    H = [zero_state]

    deadline = None if time_limit is None else time.time() + time_limit

    for t in range(n):
        if deadline is not None and time.time() > deadline:
            raise TimeoutError(
                "solve_dp exceeded the %.1f s time limit at job %d/%d"
                % (time_limit, t, n)
            )
        j = johnson[t]
        wj = w[j]
        max_block = weight_to_block[wj]  # largest i with W[i] >= wj

        candidates: List[_State] = []
        for state in H:
            for i in range(max_block + 1):
                candidates.append(state.copy_with_job(i, a[j], b[j], wj))

        H = _merge(candidates)

    # --- Step 4: feasibility check (L_i must be either 0 or W_i) ---
    feasible = [s for s in H if all(s.L[i] in (0.0, W[i]) for i in range(K))]
    if not feasible:
        return {"obj": float("inf"), "blocks": [], "order": [], "wcmax": float("inf")}

    # --- Step 5: calculate best objective via Algorithm 1 ---
    best_value = float("inf")
    best_state: _State | None = None
    for s in feasible:
        value = block_concatenation_and_evaluation(
            list(s.A), list(s.B), list(s.C), list(s.L)
        )
        if value < best_value:
            best_value = value
            best_state = s

    if best_state is None:  # should not happen
        return {"obj": float("inf"), "blocks": [], "order": [], "wcmax": float("inf")}

    # --- Step 6: backtrack to recover block assignment for every job ---
    job_to_block = [-1] * n
    cur = best_state
    # Walk backwards over the Johnson sequence
    for t in range(n - 1, -1, -1):
        j = johnson[t]
        job_to_block[j] = cur.block
        cur = cur.prev
        if cur is None and t > 0:
            raise RuntimeError("Backtracking failed: chain shorter than expected")

    # Build blocks and sequence jobs inside each block by Johnson's rule.
    blocks: List[List[int]] = [[] for _ in range(K)]
    for j in range(n):
        blocks[job_to_block[j]].append(j)

    for i in range(K):
        jobs_in_block = blocks[i]
        seq = johnson_sequence(
            [a[j] for j in jobs_in_block], [b[j] for j in jobs_in_block]
        )
        blocks[i] = [jobs_in_block[p] for p in seq]

    order: List[int] = []
    for i in range(K):
        order.extend(blocks[i])

    return {
        "obj": best_value,
        "wcmax": best_value,
        "blocks": blocks,
        "order": order,
    }


def wcmax_of_order(order: List[int], a: List[float], b: List[float], w: List[float]) -> float:
    """
    Compute the WCmax of a given permutation via the standard flow-shop recurrence
    (paper eq:completion):
        C_{pi(j)} = max_{1<=i<=j} { sum_{h=1..i} a_{pi(h)} + sum_{h=i..j} b_{pi(h)} },
        WCmax = max_j w_{pi(j)} C_{pi(j)}.
    """
    n = len(order)
    wc = 0.0
    for j in range(n):
        best = 0.0
        for i in range(j + 1):
            sa = sum(a[order[h]] for h in range(i + 1))
            sb = sum(b[order[h]] for h in range(i, j + 1))
            best = max(best, sa + sb)
        wc = max(wc, w[order[j]] * best)
    return wc


# ---------------------------------------------------------------------------
# Experiment harness (paper Section 6.1)
#
# Each configuration is replicated over INSTANCES_PER_CONFIG random instances.
# For every instance the best objective value found by the method and its CPU
# time are recorded, and the two are averaged over the instances to give the
# comparison result (paper Section 6.1.3).
# ---------------------------------------------------------------------------

INSTANCES_PER_CONFIG = 20      # paper Section 6.1: instances per configuration
PROC_LO, PROC_HI = 1, 10       # processing times ~ uniform on {1, ..., 10}

#: name of this module, used to tag the per-instance records
LABEL = "DP"

#: where the per-instance records go when the caller names no file: the
#: folder of the scale the benchmark belongs to
RECORD_DIR = Path(__file__).resolve().parent / "记录"

#: how a weight setting is written in the records, and in the tables of the
#: paper: by the number of distinct weights it produces.  K is that number for
#: every drawn regime -- the narrow one takes it as the parameter K, and the
#: independent and correlated ones from WIDE_K -- while the unrestricted regime
#: has no such number and is named instead.
def weight_label(weights, K):
    return "all weights" if weights == "free" else "K=%s" % K


#: what the record says about optimality, in the words of the live output of the
#: drivers: True when the method closed the instance, False when it ran into the
#: time limit, and None for a heuristic, which proves nothing about optimality
STATUS = {True: "optimal", False: "time limit", None: "-"}


def record_instance(path, n, weights, seed, idx, total, obj, seconds,
                    K=None, proc_hi=PROC_HI, proved=None, base=None):
    """
    Append one line for a finished instance, and flush it at once.

    The line is written as soon as that instance is done, not when the whole
    benchmark is over, so that a run which is interrupted or killed still holds
    every instance it has already solved.  `path` may be a str or a Path; its
    parent directory is created if it does not exist.  The fields are those of
    the live line of the drivers -- label, n, weight setting, processing-time
    range, instance, value, gap, status and running time -- preceded by the seed
    of the instance and the moment it finished.  The gap is the one the method
    reports on, `base` being the reference it computed for the instance; a
    method that hands none, as the exact ones do, shows a dash there.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write("%s  %-5s n=%-4d %-6s %-7s | seed=%-7d | instance %2d/%-2d "
                 "| value %-12s | gap %9s | %-10s %9s\n"
                 % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), LABEL, n,
                    weight_label(weights, K), "[%d,%d]" % (PROC_LO, proc_hi),
                    seed, idx, total,
                    "none" if obj is None else "%.1f" % obj,
                    "-" if obj is None or base is None or base == 0
                    else "%+.2f%%" % (100.0 * (obj - base) / base),
                    STATUS.get(proved, "-"),
                    "%.2f ms" % (1000.0 * (seconds or 0.0))))




#: number of distinct weights of the two wide regimes of paper Section 6.1.1; the
#: small scale uses the narrow regime instead, whose count is the parameter K
WIDE_K = {"indep": 3, "corr": 9}

#: weight settings of paper Section 6.1.1
#:   "narrow"  weights normal on {1, ..., K} with K small, so that few weight
#:             classes keep the exact methods tractable;
#:   "indep"   weights normal on {1, ..., 3}, independent of the processing times;
#:   "corr"    the jobs split into 9 weight classes by the rank of a_j + b_j, so
#:             that the heaviest jobs are also the longest;
#:   "free"    weights normal on {1, ..., n}, the unrestricted regime of the
#:             large scale of paper Table 1: as many values as there are jobs.
WEIGHT_SETTINGS = ("narrow", "indep", "corr", "free")


def _normal_int(rng, lo, hi):
    """
    One integer drawn from a normal distribution on lo, ..., hi.

    The mean is the middle of the range and the standard deviation a sixth of
    its width, so that the range spans three standard deviations on either side
    of the mean: the values near the middle are the likely ones and the two ends
    are rare without being out of reach.  The draw is rounded to an integer and
    clamped to the range, and the small probability mass outside the range is
    folded onto its two ends.
    """
    if hi <= lo:
        return lo
    mu = 0.5 * (lo + hi)
    sigma = (hi - lo) / 6.0
    return max(lo, min(hi, int(round(rng.gauss(mu, sigma)))))


def gen_instance(n, K, rng, geometric=False, weights="narrow", proc_hi=PROC_HI):
    """
    One random instance of the benchmark protocol (paper Section 6).

    The weights come from a normal distribution on the integers of their
    range, with the mean at the middle of the range and the standard deviation
    a sixth of its width, so that the two ends of the range are three standard
    deviations from the mean.  The processing times a_j and b_j are drawn
    uniformly on {PROC_LO, ..., proc_hi}, the upper end of the range being
    the one paper Section 6.1 gives the scale: [1,40] and [1,80] on the two
    comparison scales, and [1,20], [1,40] and [1,60] on the geometric one.  The
    weights follow the setting `weights`: the narrow regime draws them on
    {1, ..., K}, so that K is the number of values they can take; the
    independent regime draws them on {1, ..., 3}; the correlated regime sorts
    the jobs by a_j + b_j and cuts that order into 9 equal classes, so that the
    heaviest jobs are also the longest, which is a construction rather than a
    draw; and the free regime draws them on {1, ..., n}, which places no bound
    on how many values they take.  `geometric` draws the exponent of the ladder
    {1, 10, ..., 10^(K-1)} instead, the rule of the first scale of paper
    Section 6.1, so that the K weight classes are decades apart rather than
    neighbouring integers; it takes precedence over `weights` when set.
    """
    if weights not in WEIGHT_SETTINGS:
        raise ValueError("unknown weight setting: %r" % (weights,))
    a = [rng.randint(PROC_LO, proc_hi) for _ in range(n)]
    b = [rng.randint(PROC_LO, proc_hi) for _ in range(n)]
    if geometric:
        w = [10 ** _normal_int(rng, 0, K - 1) for _ in range(n)]
    elif weights == "narrow":
        w = [_normal_int(rng, 1, K) for _ in range(n)]
    elif weights == "indep":
        w = [_normal_int(rng, 1, WIDE_K["indep"]) for _ in range(n)]
    elif weights == "free":
        w = [_normal_int(rng, 1, n) for _ in range(n)]
    else:                                   # "corr"
        k = WIDE_K["corr"]
        order = sorted(range(n), key=lambda j: a[j] + b[j])
        w = [0] * n
        for rank, j in enumerate(order):
            w[j] = 1 + rank * k // n
    return a, b, w


def solve_instance(a, b, w, time_limit=None, repeats=1):
    """
    One instance, solved by the dynamic program.

    Returns the optimal value (`None` when the time limit cut the instance
    short), the CPU time it took, whether the instance was settled, and `None`
    in place of a reference value: the dynamic program is exact and is read on
    the number of instances it settles rather than on a gap.  The deadline of
    the dynamic program is checked between jobs, so a job already under way can
    end past the limit; an instance whose final running time is past the limit
    is counted as cut short as well, exactly as one the check caught.

    One instance of the benchmark protocol is exactly this call, so a driver that
    draws the instances itself can run the dynamic program on the very instance
    the other methods of the comparison are run on.
    """
    best = float("inf")
    total = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        try:
            res = solve_dp(a, b, w, time_limit=time_limit)
        except TimeoutError:
            break
        total += time.perf_counter() - t0
        best = min(best, res["obj"])
    obj = best if best < float("inf") else None
    seconds = total / repeats if obj is not None else None
    # The deadline is checked once per job, and the merge step of a job can
    # overshoot it by a wide margin: an instance whose final running time is
    # past the limit is counted as cut short all the same, and its value is
    # dropped, so that the record and the tables read the limit consistently.
    if obj is not None and time_limit is not None and seconds > time_limit:
        return None, None, False, None
    return obj, seconds, obj is not None, None


def benchmark(n=8, K=2, instances=INSTANCES_PER_CONFIG, seed=42, first=1,
              geometric=False, weights="narrow", repeats=1, time_limit=None,
              progress=None, proc_hi=PROC_HI, log_path=None):
    """
    Run the exact DP on `instances` random instances and aggregate the result.

    The DP is deterministic (`repeats` > 1 changes nothing) and exact, so the
    mean objective it reports is the mean optimum of the sampled instances --
    the reference value z_ref of paper Section 6.1.  Its running time
    O(n K V^(3K-3)) is pseudo-polynomial, so the benchmark is meaningful only on
    small configurations; `time_limit` (seconds) aborts an instance that exceeds
    `first` is the number of the first instance to run, 1 by default.  The
    instances before it are still drawn from the stream the seed gives, so that
    every instance keeps the sample it is meant to have, but they are not solved;
    the values returned cover the instances from `first` on, and so does the
    record file.  A run that was interrupted can then be continued at the
    instance after the last one it solved.

    it, and such instances are counted in `failed` rather than dropped.

    Returns
    -------
    dict with keys
        mean_obj  : mean over the solved instances of the optimal objective
                    (comparison result of paper Section 6.1.3)
        best_obj  : best objective value over all instances
        mean_time : mean CPU time of a single run, in seconds
        solved    : number of instances solved within the time limit
        failed    : number of instances aborted by the time limit
        objs, times : the per-instance values
    """
    # Records go to the file the caller names, or to one of our own tagged with
    # the time this benchmark started.
    if log_path is None:
        log_path = (RECORD_DIR / "DP" / ("%s_%s.txt"
                    % (LABEL, datetime.now().strftime("%Y%m%d-%H%M%S"))))
    rng = random.Random(seed)
    # The instances before `first` are drawn and dropped, so that the stream
    # reaches instance `first` where it would have, had the run never stopped.
    for _ in range(first - 1):
        gen_instance(n, K, rng, geometric, weights, proc_hi)
    objs, times = [], []
    failed = 0
    for idx in range(first - 1, instances):
        a, b, w = gen_instance(n, K, rng, geometric, weights, proc_hi)
        obj, seconds, proved, _ = solve_instance(a, b, w, time_limit=time_limit,
                                                 repeats=repeats)
        objs.append(obj)
        times.append(seconds)
        if obj is None:
            failed += 1
        record_instance(log_path, n, weights, seed, idx + 1, instances,
                        obj, seconds, K,                 # on disk before the next
                        proc_hi=proc_hi, proved=proved)
        if progress is not None:          # live line for a long-running study
            # the dynamic program is exact, so a value it returns within the
            # time limit is the optimum of the instance
            progress(idx + 1, instances, obj, seconds, proved)

    vals = [o for o in objs if o is not None]
    secs = [t for t in times if t is not None]
    return {
        "n": n, "K": K, "instances": instances,
        "mean_obj": statistics.fmean(vals) if vals else float("nan"),
        "best_obj": min(vals) if vals else float("nan"),
        "mean_time": statistics.fmean(secs) if secs else float("nan"),
        "solved": len(vals),
        "failed": failed,
        "objs": objs,
        "times": times,
    }


def report(res, label="DP"):
    """Single-line summary of a benchmark result."""
    return ("%-8s n=%4d K=%2d | solved=%2d/%2d | mean opt=%9.2f | best opt=%9.2f"
            " | mean time=%9.2f ms"
            % (label, res["n"], res["K"], res["solved"], res["instances"],
               res["mean_obj"], res["best_obj"],
               1000.0 * res["mean_time"]))


if __name__ == "__main__":
    main()
