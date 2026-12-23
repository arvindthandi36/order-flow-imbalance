"""Tests for the single command that rebuilds everything."""

from __future__ import annotations

import pytest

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
    run_all,
)


def test_the_steps_run_in_the_order_in_which_each_needs_the_one_before(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []
    for step, _ in run_all.STEPS:  # every step is replaced, so that this test never touches the real data
        monkeypatch.setattr(step, "run", lambda name=step.__name__: called.append(name))
    run_all.run()
    # The order books and LOBSTER's tables must exist before they are checked, measured and cut into windows.
    modules = [day_choice, prepare, lobster, day_checks, profile, imbalance, regressions, regression_plots]
    modules.append(quantlab_run)  # it needs nothing from the others
    modules.append(report)  # last: it reads what every other step wrote
    assert called == [module.__name__ for module in modules]
    assert [step for step, _ in run_all.STEPS] == modules


def test_a_step_that_fails_stops_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    called: list[str] = []

    def broken() -> None:
        raise RuntimeError("the download needs a login")

    monkeypatch.setattr(day_choice, "run", lambda: called.append("day_choice"))
    monkeypatch.setattr(prepare, "run", lambda: called.append("prepare"))
    monkeypatch.setattr(lobster, "run", broken)
    monkeypatch.setattr(day_checks, "run", lambda: called.append("day_checks"))
    monkeypatch.setattr(profile, "run", lambda: called.append("profile"))
    for later in (imbalance, regressions, regression_plots, quantlab_run, report):
        monkeypatch.setattr(later, "run", lambda: called.append("a later step"))
    with pytest.raises(RuntimeError, match="needs a login"):
        run_all.run()
    assert called == ["day_choice", "prepare"]  # nothing after the failed step was run
