"""Tests for the cached-data analysis layer (analysis/). Run: python -m pytest -q tests/test_analysis.py"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.core import (boot_aurc_gain, boot_selective, counterfactual_answer, kappa_binary,  # noqa: E402
                           positions, risk_coverage, selective)


# ------------------------------------------------------------------ toy graph
def toy_question():
    """c1 = 100 (FACT), c2 = 80 (FACT), c3 = (c1 - c2) / c2 (CALC, final)."""
    claims = {
        "c1": {"id": "c1", "type": "FACT", "value": 100.0, "expr": None, "depends_on": []},
        "c2": {"id": "c2", "type": "FACT", "value": 80.0, "expr": None, "depends_on": []},
        "c3": {"id": "c3", "type": "CALC", "value": None, "expr": "(c1 - c2) / c2", "depends_on": ["c1", "c2"]},
    }
    return {"claims": claims, "order": ["c1", "c2", "c3"], "final": "c3"}


def test_selective_basic():
    r = selective([1, 1, 0, 0], [1, 1, 1, 0])
    assert r["coverage"] == 0.75 and r["answered"] == 3
    assert math.isclose(r["selective_accuracy"], 2 / 3)
    assert r["wrong_answered"] == 1 and r["wrong_abstained"] == 1 and r["right_abstained"] == 0


def test_selective_nothing_answered():
    r = selective([1, 0], [0, 0])
    assert r["coverage"] == 0 and math.isnan(r["selective_accuracy"])


def test_risk_coverage_and_aurc():
    pts, aurc = risk_coverage([1, 1, 0, 0], [0, 0, 1, 1])
    assert [(p["coverage"], p["risk"]) for p in pts] == [(0.5, 0.0), (1.0, 0.5)]
    assert math.isclose(aurc, 0.5 * 0 + 0.5 * 0.5)
    # coverage is non-decreasing and the last point is full coverage
    pts, _ = risk_coverage([1, 0, 1, 1, 0], [3, 1, 0, 2, 2])
    covs = [p["coverage"] for p in pts]
    assert covs == sorted(covs) and covs[-1] == 1.0


def test_constant_score_equals_random():
    c = [1, 0, 1, 1]
    _, aurc = risk_coverage(c, [0, 0, 0, 0])
    assert math.isclose(aurc, 1 - np.mean(c))
    g = boot_aurc_gain(c, [0, 0, 0, 0], n=200)
    assert math.isclose(g["gain"], 0.0, abs_tol=1e-12) and g["ci"] == [0.0, 0.0]


def test_perfect_ranking_has_positive_gain():
    c = [1] * 8 + [0] * 2
    g = boot_aurc_gain(c, [1 - x for x in c], n=200)
    assert g["gain"] > 0 and g["ci"][0] >= 0


def test_boot_selective_full_coverage_is_zero_difference():
    c = [1, 0, 1, 1, 0, 1]
    b = boot_selective(c, [1] * 6, c, n=200)
    assert b["diff_vs_reference_ci"] == [0.0, 0.0] and b["coverage_ci"] == [1.0, 1.0]
    b = boot_selective(c, [0] * 6, c, n=50)
    assert b["skipped_empty"] == 50


def test_kappa_binary():
    assert kappa_binary([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert math.isclose(kappa_binary([1, 0, 1, 0], [0, 1, 0, 1]), -1.0)
    assert math.isnan(kappa_binary([0, 0], [0, 0]))   # no variation: undefined
    assert math.isnan(kappa_binary([], []))


def test_counterfactual_recomputes_descendants():
    q = toy_question()
    assert math.isclose(counterfactual_answer(q, "c2", 50.0), 1.0)    # (100 - 50) / 50
    assert math.isclose(counterfactual_answer(q, "c3", 0.3), 0.3)


def test_positions_from_cached_verdicts():
    q = toy_question()
    ver = {"V1": {"c1": {"flag": True, "nei": False, "proposed": 110.0}},
           "V3": {"c1": {"value": 100.0}, "c2": {"value": 75.0}, "c3": {"value": None}},
           "V2": {"c3": {"indep_expr": "(c1 - c2) / c2"}}}
    p = positions(q, ver)
    assert p["c1"]["V1"] == {"pos": "flag", "proposed": 110.0}
    assert p["c1"]["V3"]["pos"] == "pass"
    assert p["c2"]["V3"] == {"pos": "flag", "proposed": 75.0}
    assert p["c3"]["V3"]["pos"] == "nei"
    assert p["c3"]["V2"]["pos"] == "pass"
    # positions at corrected values: V3 now agrees with c2 = 75
    p2 = positions(q, ver, {"c1": 100.0, "c2": 75.0, "c3": 25 / 75})
    assert p2["c2"]["V3"]["pos"] == "pass"


# ------------------------------------------------------------------ cached real data (skipped if absent)
OUT = os.path.join(ROOT, "out", "test")
HAVE = all(os.path.exists(os.path.join(OUT, f)) for f in ("s1.json", "s2.json", "verdicts.json", "results.json"))


def _digest(d):
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            with open(os.path.join(root, f), "rb") as fh:
                h.update(f.encode() + fh.read())
    return h.hexdigest()


@pytest.mark.skipif(not HAVE, reason="cached test-split outputs not present")
def test_reproduces_published_results_and_writes_nothing_else():
    from fv import load_config
    from analysis import run_analysis as ra
    before = {d: _digest(os.path.join(ROOT, d)) for d in ("cache", os.path.join("out", "test"))}
    cfg = load_config()
    st = ra.load_state(cfg, "test")
    with open(os.path.join(OUT, "results.json")) as f:
        res = json.load(f)
    acc = lambda m: np.mean([m[k] for k in st["qids"]])  # noqa: E731
    assert len(st["qids"]) == res["n"] == 59
    assert math.isclose(acc(st["c1"]), res["systems"]["S1 baseline"]["accuracy"])
    assert math.isclose(acc(st["c2"]), res["systems"]["S2 tool-using agent"]["accuracy"])
    for name, row in res["configs"].items():
        c = {k: st["outcomes"][name][k]["correct"] for k in st["qids"]}
        assert math.isclose(acc(c), row["accuracy"]), name
    ab = ra.abstention(st)
    p0 = ab["policies"]["P0 S3, always answer"]
    assert math.isclose(p0["selective_accuracy"], res["systems"]["S3 verified agent (cascade)"]["accuracy"])
    # nested policies: coverage never increases
    covs = [r["coverage"] for r in ab["policies"].values()]
    assert covs == sorted(covs, reverse=True)
    assert ra.confidence_check(st)["usable"] is False
    ra.disagreement(st)
    after = {d: _digest(os.path.join(ROOT, d)) for d in ("cache", os.path.join("out", "test"))}
    assert before == after, "analysis must not modify cached data or original results"
