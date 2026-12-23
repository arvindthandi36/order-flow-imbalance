"""Rebuild every result and figure from the source data with one command.

Run with:  python -m ofi.run_all

The steps run in this order, each reading what the ones before it wrote:

1. ofi.day_choice   screen Nasdaq's sample days and confirm the one studied
2. ofi.prepare      Nasdaq's file -> the five order books of 27 March 2019, checked
3. ofi.lobster      LOBSTER's sample files -> the tables of 21 June 2012
4. ofi.day_checks   both days through the same checks
5. ofi.profile      the session minute by minute, and its figure
6. ofi.imbalance    order flow imbalance, event by event and in windows
7. ofi.regressions  price change against imbalance: fit, intervals, depth, out of sample, prediction
8. ofi.regression_plots   the two figures of the regressions
9. ofi.quantlab_run  the same measurement on one default run of QuantLab's simulated exchange
10. ofi.report      README.md and INTERVIEW_NOTES.md, written from their templates and the results

Each step writes its numbers to the results folder. On a first run the source
files are downloaded (Nasdaq's file is 5.5 GB) and their addresses, download
times and fingerprints are recorded in data/manifest.json. Later runs need no
network. What they read from disk (LOBSTER's files, the saved pages, and the
per-stock files cut from Nasdaq's file) is first checked against the
fingerprint recorded for it. Nasdaq's file itself is read, and checked in the
same way, only when that cut has to be made again (see ofi.prepare).

The last step needs QuantLab, a separate project, in a folder beside this
one (ofi.quantlab_run says where and how to get it). It is only read.
"""

from __future__ import annotations

import time
from types import ModuleType

from ofi import (
    day_checks,
    day_choice,
    imbalance,
    lobster,
    prepare,
    profile,
    quantlab_run,
    regression_plots,
    regressions,
    report,
)

# Each step is a module whose run() function can be called with no arguments.
STEPS: tuple[tuple[ModuleType, str], ...] = (
    (day_choice, "screen Nasdaq's sample days"),
    (prepare, "rebuild and check the order books of the main day"),
    (lobster, "read LOBSTER's sample files for the second day"),
    (day_checks, "put both days through the same checks"),
    (profile, "measure the session minute by minute and draw it"),
    (imbalance, "compute the order flow imbalance and cut it into windows"),
    (regressions, "fit the regressions and their intervals"),
    (regression_plots, "draw the figures of the regressions"),
    (quantlab_run, "run the simulated exchange once and measure it the same way"),
    (report, "write the README and the interview notes from the results"),
)


def run() -> None:
    """Run every step in order. A step that fails stops the run."""
    started = time.perf_counter()
    for number, (step, purpose) in enumerate(STEPS, start=1):
        name = step.__name__.rpartition(".")[2]
        print(f"[{number}/{len(STEPS)}] {name}: {purpose}", flush=True)
        step.run()
    print(f"all {len(STEPS)} steps finished in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    run()
