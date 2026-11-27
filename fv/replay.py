"""Apply any subset of checks to cached verdicts and recompute answers offline.

Corrections are applied in topological order. After a parent is corrected, every
descendant is re-compared against the cached verifier outputs using its new value.
This is valid without new model calls because V2(b) and V3 never see claim values
(their outputs depend only on the report and the question forms), V1 only checks FACT
claims (which have no parents), and V4 is code. So the "live" end-to-end pipeline
(correct -> recompute -> re-verify descendants) is reproduced exactly from the cache.
"""
from . import graph
from .verify import REL_V2, _close_scaled

CHECKS = ("V1", "V2", "V3", "V4")
PRIORITY = ("V3", "V1", "V2")  # whose value is used when several checks propose one
DEFAULT = {"FACT": ("V1", "V4"), "CONCLUSION": ("V1", "V4"), "CALC": ("V2", "V4")}


def _verdict_now(check, cid, claims, verdicts, vals):
    """A check's (flag, nei, proposed) for claim cid at its current value."""
    v = verdicts.get(check, {}).get(cid)
    if v is None:
        return None
    cur = vals.get(cid)
    if check == "V3":
        x = v.get("value")
        if x is None or cur is None:
            return (False, True, None)
        ok, _ = _close_scaled(x, cur, 0.01)
        return (not ok, False, None if ok else x)
    if check == "V2":
        expr = v.get("indep_expr")
        if not expr or cur is None:
            return (False, True, None)
        desc = graph.descendants(claims, cid) | {cid}
        try:
            iv = graph.safe_eval(expr, {k: x for k, x in vals.items() if k not in desc})
        except Exception:  # noqa: BLE001
            return (False, True, None)
        ok, _ = _close_scaled(iv, cur, REL_V2)
        return (not ok, False, None if ok else iv)
    return (v["flag"], v["nei"], v.get("proposed"))


def resolve(q, verdicts, enabled, cascade=False):
    """q: an S2 record (claims, order, final, values). Returns the S3 outcome for this config."""
    claims, order, final = q["claims"], q["order"], q["final"]
    enabled = tuple(c for c in CHECKS if c in enabled)
    overrides, corrections, unresolved, escalated = {}, [], [], []
    tokens = 0.0
    # cost: what this config would have spent
    for cid, c in claims.items():
        run_here = DEFAULT[c["type"]] if cascade else enabled
        for chk in run_here:
            if chk in enabled and cid in verdicts.get(chk, {}):
                tokens += verdicts[chk][cid]["tokens"]
    for cid in order:
        vals = graph.execute(claims, order, overrides)
        if vals.get(cid) is None:
            continue
        ctype = claims[cid]["type"]
        if cascade:
            first = [c for c in DEFAULT[ctype] if c in enabled]
            res = {c: _verdict_now(c, cid, claims, verdicts, vals) for c in first}
            doubtful = any(r and (r[0] or r[1]) for r in res.values())
            if not doubtful:
                continue
            if "V3" in enabled and cid in verdicts.get("V3", {}):
                escalated.append(cid)
                tokens += verdicts["V3"][cid]["tokens"]
                r3 = _verdict_now("V3", cid, claims, verdicts, vals)
                if r3[0] and r3[2] is not None:
                    overrides[cid] = r3[2]
                    corrections.append({"claim": cid, "old": vals[cid], "new": r3[2], "by": "V3"})
                elif r3[1]:
                    unresolved.append(cid)
                continue
            proposals = [(c, r[2]) for c, r in res.items() if r and r[0] and r[2] is not None]
        else:
            res = {c: _verdict_now(c, cid, claims, verdicts, vals) for c in enabled}
            proposals = [(c, r[2]) for c, r in res.items() if r and r[0] and r[2] is not None]
            if not proposals and any(r and (r[0] or r[1]) for r in res.values()):
                unresolved.append(cid)
        if proposals:
            proposals.sort(key=lambda p: PRIORITY.index(p[0]) if p[0] in PRIORITY else 9)
            by, x = proposals[0]
            overrides[cid] = x
            corrections.append({"claim": cid, "old": vals[cid], "new": x, "by": by})
        elif cascade and any(r and (r[0] or r[1]) for r in res.values()):
            unresolved.append(cid)
    vals = graph.execute(claims, order, overrides)
    return {"answer": vals.get(final), "corrections": corrections, "unresolved": unresolved,
            "escalated": escalated, "tokens": tokens}


def original_flags(q, verdicts):
    """Per claim, per check: did the check flag the ORIGINAL claim (for detection metrics)."""
    out = {}
    for cid in q["claims"]:
        out[cid] = {}
        for chk in CHECKS:
            v = verdicts.get(chk, {}).get(cid)
            if v is not None:
                out[cid][chk] = {"flag": bool(v["flag"]), "nei": bool(v["nei"])}
    return out


def configs():
    """The ablation grid (report 5.4): none, each check alone, leave-one-out, all, cascade."""
    grid = {"S2 (no verification)": ((), False)}
    for c in CHECKS:
        grid[f"{c} only"] = ((c,), False)
    for c in CHECKS:
        grid[f"all except {c}"] = (tuple(x for x in CHECKS if x != c), False)
    grid["all four (verify-all)"] = (CHECKS, False)
    grid["cascade: V1/V2+V4, then V3"] = (CHECKS, True)
    return grid
