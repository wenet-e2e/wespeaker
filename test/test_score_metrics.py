import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("matplotlib")

# Load the module from its file: importing the ``wespeaker`` package pulls in
# the CLI and its audio dependencies, which these tests do not need.
_PATH = (Path(__file__).resolve().parents[1] / "wespeaker" / "utils" /
         "score_metrics.py")
_SPEC = importlib.util.spec_from_file_location("score_metrics", _PATH)
score_metrics = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(score_metrics)

TRIALS = [(0.9, 1), (0.8, 1), (0.5, 1), (0.5, 1), (0.5, 0), (0.5, 0),
          (0.2, 0), (0.1, 0)]


def _eer(trials):
    scores = np.array([s for s, _ in trials])
    labels = np.array([lab for _, lab in trials])
    fnr, fpr = score_metrics.compute_pmiss_pfa_rbst(scores, labels)
    eer, _ = score_metrics.compute_eer(fnr, fpr, scores)
    return eer


def test_eer_does_not_depend_on_order_of_tied_trials():
    eers = {round(_eer(p), 10) for p in itertools.permutations(TRIALS)}
    assert eers == {0.25}


def test_min_dcf_does_not_depend_on_order_of_tied_trials():
    dcfs = set()
    for p in itertools.permutations(TRIALS):
        scores = np.array([s for s, _ in p])
        labels = np.array([lab for _, lab in p])
        fnr, fpr = score_metrics.compute_pmiss_pfa_rbst(scores, labels)
        dcfs.add(round(score_metrics.compute_c_norm(fnr, fpr, 0.01), 10))
    assert len(dcfs) == 1


def test_rates_unchanged_without_ties():
    scores = np.array([0.9, 0.1, 0.7, 0.3, 0.5, 0.6])
    labels = np.array([1, 0, 1, 0, 0, 1])
    fnr, fpr = score_metrics.compute_pmiss_pfa_rbst(scores, labels)
    # sorted labels: 0 (0.1), 0 (0.3), 0 (0.5), 1 (0.6), 1 (0.7), 1 (0.9)
    np.testing.assert_allclose(fnr, [0, 0, 0, 1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(fpr, [2 / 3, 1 / 3, 0, 0, 0, 0])
