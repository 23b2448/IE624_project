"""Pure calculations for the cached-data analysis layer (no I/O, no model calls).

Abstention / selective prediction, risk-coverage curves, paired bootstrap of
selective accuracy, and verifier agreement statistics.
"""
import numpy as np

from fv import graph
from fv.replay import _verdict_now


# ------------------------------------------------------------------ selective prediction
def selective(correct, answered):
    """Coverage, selective accuracy and selective risk for one abstention decision.

    correct[i]  1 if the system's answer to question i is correct, else 0
    answered[i] 1 if the system answers question i, 0 if it abstains
    Selective accuracy is NaN when nothing is answered.
    """
    c = np.asarray(correct, float)
    a = np.asarray(answered, bool)
    n_ans = int(a.sum())
    cov = n_ans / len(c) if len(c) else float("nan")
    acc = float(c[a].mean()) if n_ans else float("nan")
    return {"n": len(c), "answered": n_ans, "coverage": cov, "selective_accuracy": acc,
            "selective_risk": 1 - acc if n_ans else float("nan"),
            "wrong_answered": int(((1 - c) * a).sum()),
            "wrong_abstained": int(((1 - c) * ~a).sum()),
            "right_abstained": int((c * ~a).sum())}


def risk_coverage(correct, score):
    """Risk-coverage curve for a risk score (higher = more doubtful).

    Questions are answered in order of increasing score; tied scores are added
    together, so each point is a threshold policy 'answer iff score <= t'.
    Returns the curve points (coverage 0 excluded) and the area under the
    risk-coverage curve (AURC, step integral over coverage).
    """
    c = np.asarray(correct, float)
    s = np.asarray(score, float)
    pts = []
    for t in sorted(set(s.tolist())):
        a = s <= t
        r = selective(c, a)
        pts.append({"threshold": t, "coverage": r["coverage"], "risk": r["selective_risk"],
                    "selective_accuracy": r["selective_accuracy"], "answered": r["answered"]})
    aurc, prev = 0.0, 0.0
    for p in pts:
        aurc += (p["coverage"] - prev) * p["risk"]
        prev = p["coverage"]
    return pts, aurc


def boot_selective(correct, answered, reference, n=1000, seed=0):
    """Paired bootstrap over questions.

    Returns 95% percentile intervals for coverage, selective accuracy, and the
    difference (selective accuracy - reference accuracy), where reference is the
    full-coverage correctness of a comparison system on the same questions.
    Resamples in which nothing is answered are skipped (and counted).
    """
    c = np.asarray(correct, float)
    a = np.asarray(answered, bool)
    ref = np.asarray(reference, float)
    rng = np.random.default_rng(seed)
    cov, acc, diff, skipped = [], [], [], 0
    for _ in range(n):
        i = rng.integers(0, len(c), len(c))
        ai = a[i]
        cov.append(ai.mean())
        if not ai.any():
            skipped += 1
            continue
        sa = c[i][ai].mean()
        acc.append(sa)
        diff.append(sa - ref[i].mean())

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if x else [float("nan")] * 2

    return {"coverage_ci": ci(cov), "selective_accuracy_ci": ci(acc), "diff_vs_reference_ci": ci(diff),
            "resamples": n, "skipped_empty": skipped}


def boot_aurc_gain(correct, score, n=1000, seed=0):
    """Bootstrap 95% CI of (random-abstention AURC - score AURC); positive = score ranks better.

    Random abstention has expected selective risk equal to the overall error rate at every
    coverage, so its AURC equals the overall error rate of the resample."""
    c = np.asarray(correct, float)
    s = np.asarray(score, float)
    rng = np.random.default_rng(seed)
    g = []
    for _ in range(n):
        i = rng.integers(0, len(c), len(c))
        _, a = risk_coverage(c[i], s[i])
        g.append((1 - c[i].mean()) - a)
    _, a0 = risk_coverage(c, s)
    return {"gain": float((1 - c.mean()) - a0),
            "ci": [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]}


# ------------------------------------------------------------------ verifier positions
def positions(q, verdicts, vals=None):
    """Per claim, each check's position on the claim at values `vals`
    (default: the agent's original values). Position is one of
    'pass', 'flag' (with or without a proposed value) or 'nei'; plus the proposal."""
    claims, order = q["claims"], q["order"]
    if vals is None:
        vals = graph.execute(claims, order, {})
    out = {}
    for cid in claims:
        out[cid] = {}
        for chk in ("V1", "V2", "V3", "V4"):
            r = _verdict_now(chk, cid, claims, verdicts, vals)
            if r is None:
                continue
            flag, nei, prop = r
            pos = "flag" if flag else ("nei" if nei else "pass")
            out[cid][chk] = {"pos": pos, "proposed": prop}
    return out


def counterfactual_answer(q, cid, value):
    """Final answer when only claim cid is overridden with value (descendants recomputed)."""
    vals = graph.execute(q["claims"], q["order"], {cid: value})
    return vals.get(q["final"])


def kappa_binary(x, y):
    """Cohen's kappa for two equal-length 0/1 sequences (NaN if undefined)."""
    x, y = list(x), list(y)
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")
