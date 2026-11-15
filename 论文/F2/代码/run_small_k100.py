# -*- coding: utf-8 -*-
"""
The small scale of the study, K = 100, on its own.

This is ``run_small.py`` restricted to its K=100 group: the ten instance sizes
10, 15, ..., 55 crossed with the two processing-time ranges, twenty instances
per configuration.  Everything else -- the methods, the parameters, the records,
the report -- is the driver's, so the two cannot drift apart.

Every command-line argument except ``--scale`` is passed through, ``--out``
included: with none named, the driver writes the results of this run into its
own folder under the date and the scales of the run, so nothing is overwritten.

Usage:
    python run_small_k100.py                      # the K=100 group
    python run_small_k100.py --list               # what would be run
    python run_small_k100.py --algos ga           # the GA alone
    python run_small_k100.py --instances 2        # a quick check
    python run_small_k100.py --resume <record>    # continue an earlier run
    python run_small_k100.py --out results.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

from run_small import main

HERE = Path(__file__).resolve().parent
GROUP = "small100"


def _argv():
    """The driver's command line, fixed to this group."""
    return ["--scale", GROUP] + sys.argv[1:]


if __name__ == "__main__":
    sys.exit(main(_argv()))
