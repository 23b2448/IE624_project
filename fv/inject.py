"""Injected-error experiment (report priority 5): plant one known error in each correct S2
claim graph, re-run the checks, and measure detection and correction against a known truth.

Error types (cycled so each appears about equally often):
  scale    a FACT value off by 1000x (unit/scale error)
  period   a FACT value replaced by another number from the same report line (wrong year/column)
  row      a FACT value replaced by a number from a different table row (wrong line item)
  formula  a CALC expression changed (denominator swapped, or operands swapped)

Cost: V2(b) and V3 never see claim values and their prompts are unchanged, so their outputs
come from the cache. Only V1 (which sees values) makes one new call per question.
"""
import copy
import random
import re

from . import graph
from .data import render
from .graph import to_number

TYPES = ("scale", "period", "row", "formula")


def _line_numbers(text, exclude):
    out = []
    for tok in re.findall(r"\(?-?\$?\s?\d[\d,]*\.?\d*\)?%?", text):
        x = to_number(tok)
        if x is None or abs(x - exclude) < 1e-9 * max(1, abs(exclude)):
            continue
        if re.fullmatch(r"(19|20)\d\d", tok.strip()):
            continue  # years are labels, not values
        out.append(x)
    return out


def _ancestors(claims, final):
    seen, stack = set(), [final]
    while stack:
        c = stack.pop()
        for d in claims[c]["depends_on"]:
            if d not in seen:
                seen.add(d)
                stack.append(d)
    return seen | {final}


def _mutate_expr(expr):
    m = re.fullmatch(r"\s*\(\s*(c\d+)\s*-\s*(c\d+)\s*\)\s*/\s*(c\d+)\s*", expr)
    if m and m.group(3) == m.group(2):
        return f"({m.group(1)} - {m.group(2)}) / {m.group(1)}"   # divide by the new value
    m = re.fullmatch(r"\s*(c\d+)\s*-\s*(c\d+)\s*", expr)
    if m:
        return f"{m.group(2)} - {m.group(1)}"                      # operands swapped
    m = re.fullmatch(r"\s*(c\d+)\s*/\s*(c\d+)\s*", expr)
    if m:
        return f"{m.group(2)} / {m.group(1)}"                      # ratio inverted
    if "+" in expr:
        return expr.replace("+", "-", 1)
    return None


def plant(q, rec, kind, rng):
    """Return (perturbed q, record) or (None, reason)."""
    claims, order, final = q["claims"], q["order"], q["final"]
    path = _ancestors(claims, final)
    _, lines = render(rec)
    facts = [c for c in order if c in path and claims[c]["type"] == "FACT" and claims[c]["value"] is not None]
    calcs = [c for c in order if c in path and claims[c]["type"] == "CALC"]
    rng.shuffle(facts)
    rng.shuffle(calcs)
    tries = []
    if kind == "formula":
        for cid in calcs:
            e = _mutate_expr(str(claims[cid]["expr"]))
            if e:
                tries.append((cid, "expr", e))
    else:
        for cid in facts:
            v = claims[cid]["value"]
            if kind == "scale":
                tries.append((cid, "value", v / 1000 if abs(v) >= 1e5 else v * 1000))
            elif kind == "period":
                for x in _line_numbers(lines.get(claims[cid].get("source_ref") or "", ""), v):
                    tries.append((cid, "value", x))
            elif kind == "row":
                ref = claims[cid].get("source_ref") or ""
                others = [lid for lid in lines if lid.startswith("r") and lid not in (ref, "r0")]
                rng.shuffle(others)
                for lid in others:
                    for x in _line_numbers(lines[lid], v)[:2]:
                        tries.append((cid, "value", x))
    for cid, field, new in tries:
        qq = copy.deepcopy(q)
        c = qq["claims"][cid]
        old = c[field]
        c[field] = new
        if field == "expr":
            c["depends_on"] = sorted(graph.names_in(new), key=lambda x: int(x[1:]))
        try:
            vals = graph.execute(qq["claims"], qq["order"])
        except Exception:  # noqa: BLE001 - e.g. division by zero after the change
            continue
        if field == "value":
            c["value"] = new
        ans = vals.get(final)
        if ans is None or abs(ans - q["pred"]) <= 1e-6 * max(1, abs(q["pred"])):
            continue  # the error must change the final answer
        qq["values"] = vals
        qq["pred"] = ans
        return qq, {"qid": q["qid"], "type": kind, "claim": cid, "field": field, "old": old, "new": new,
                    "clean_answer": q["pred"], "perturbed_answer": ans}
    return None, f"no usable {kind} error"


def make_injected(cfg, s2, recs):
    """One planted error per correct S2 question; types cycled, with fallbacks when a type
    cannot change the answer for that question."""
    rng = random.Random(cfg["seed"] + 7)
    eligible = [q for q in s2 if q["correct"] and not q["failed"] and q.get("gold_status") != "ill_posed"]
    out, skipped = [], []
    for i, q in enumerate(eligible):
        kinds = list(TYPES[i % 4:]) + list(TYPES[:i % 4])  # preferred type first, then fallbacks
        for kind in kinds:
            pq, info = plant(q, recs[q["qid"]], kind, rng)
            if pq is not None:
                out.append((pq, info))
                break
        else:
            skipped.append(q["qid"])
    return out, skipped
