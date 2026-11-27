"""Verifiers V1-V4. Each returns, per claim id, a uniform verdict dict:

  {"flag": bool, "nei": bool, "proposed": float|None, "reasons": [...],
   "tokens": int (this claim's share of the call), "latency": float}

V1 and V3 are one batched call per question; tokens are split evenly across its claims.
V2(a), V4 and every comparison are deterministic code.
"""
import ast
import json
import re

from . import graph
from .graph import to_number

REL_V2 = 0.005
REL_V3 = 0.01


def _close(a, b, rel):
    return abs(a - b) <= max(rel * abs(b), 1e-6)


def _close_scaled(a, b, rel):
    """Equal, or equal up to a percent/fraction factor of 100. Returns (match, via_scale)."""
    if _close(a, b, rel):
        return True, False
    if b != 0 and (_close(a * 100, b, rel) or _close(a / 100, b, rel)):
        return True, True
    return False, False


def _norm(s):
    return re.sub(r"\s+", " ", str(s or "").lower()).strip()


def _numbers(s):
    return [x for x in (to_number(t) for t in re.findall(r"\(?-?\$?\s?\d[\d,]*\.?\d*\)?%?", str(s))) if x is not None]


def _years(s):
    return set(re.findall(r"(?:19|20)\d\d", str(s or "")))


SCALES = ("billion", "million", "thousand", "%")


def _scale(s):
    s = _norm(s)
    for w in SCALES:
        if w in s or (w == "thousand" and re.search(r"\bthousands?\b|\b000s\b", s)):
            return w
    if "percent" in s:
        return "%"
    return None


def _share(meta, n):
    toks = (meta["tokens_in"] + meta["tokens_out"]) if meta else 0
    lat = meta["latency"] if meta else 0.0
    return toks / max(n, 1), lat / max(n, 1)


# ---------------------------------------------------------------- V1 evidence
V1_SYSTEM = """You check claims against a company's annual report. The report is given as numbered lines
([t1].. text, [r0] table header, [r1].. table rows with cells separated by " | ").

For EACH claim, find the evidence in the report and return:
  id              the claim id
  span            the exact words copied from the report that state the number (verbatim, short)
  line            the line id the span is on, e.g. "r3" or "t7"
  metric          what the span measures, e.g. "net revenue"
  period          the reporting period of the span, e.g. "2015"
  unit_scale      unit and scale of the span, e.g. "USD millions", "%", "shares thousands"
  verdict         "Supported" if the span states exactly this metric, period and value;
                  "Contradicted" if the report gives a different value for this metric and period;
                  "Not enough information" if the report does not state it
  proposed_value  if Contradicted: the value the report gives (a plain number); otherwise null

Return JSON only: {"results": [ {...}, ... ]}"""


def run_v1(model, rec, report_text, lines, claims):
    targets = [c for c in claims.values() if c["type"] in ("FACT", "CONCLUSION")]
    if not targets:
        return {}
    payload = [{"id": c["id"], "text": c.get("text"), "value": c.get("value"), "unit": c.get("unit"),
                "period": c.get("period"), "source_ref": c.get("source_ref")} for c in targets]

    def val(p):
        ids = {r.get("id") for r in p.get("results", [])}
        miss = {c["id"] for c in targets} - ids
        if miss:
            raise ValueError(f"missing results for {sorted(miss)}")

    out, meta = model.call_json(f"v1/{rec['id']}", V1_SYSTEM,
                                f"REPORT\n{report_text}\n\nCLAIMS\n{json.dumps(payload)}", validate=val)
    tok, lat = _share(meta, len(targets))
    res = {r.get("id"): r for r in (out or {}).get("results", [])}
    full = _norm(report_text)
    verdicts = {}
    for c in targets:
        r = res.get(c["id"])
        v = {"flag": False, "nei": False, "proposed": None, "reasons": [], "tokens": tok, "latency": lat,
             "raw": r}
        if r is None:
            v.update(nei=True, reasons=["no V1 result"])
            verdicts[c["id"]] = v
            continue
        verdict = _norm(r.get("verdict"))
        span = _norm(r.get("span"))
        line = str(r.get("line") or "").strip("[] ")
        if verdict.startswith("not enough"):
            v["nei"] = True
            v["reasons"].append("verdict NEI")
        elif verdict != "supported":
            v["flag"] = True
            v["reasons"].append("verdict Contradicted")
            v["proposed"] = to_number(r.get("proposed_value"))
        # Code checks (report 4.5): any mismatch overrides a Supported verdict.
        if c["type"] == "FACT" and c.get("value") is not None:
            if not span or (span not in full and span not in _norm(lines.get(line, ""))):
                v["flag"] = True
                v["reasons"].append("span not found in report")
            elif not any(_close(abs(x), abs(c["value"]), 1e-6) for x in _numbers(r.get("span"))):
                v["flag"] = True
                v["reasons"].append("span does not contain the claimed value")
            if line and c.get("source_ref") and line != c["source_ref"]:
                v["flag"] = True
                v["reasons"].append(f"span line {line} != source_ref {c['source_ref']}")
            cy, sy = _years(c.get("period")), _years(r.get("period"))
            if cy and sy and not (cy & sy):
                v["flag"] = True
                v["reasons"].append(f"period {sorted(sy)} != claim period {sorted(cy)}")
            cs, ss = _scale(c.get("unit")), _scale(r.get("unit_scale"))
            if cs and ss and cs != ss:
                v["flag"] = True
                v["reasons"].append(f"scale {ss} != claim scale {cs}")
        if v["proposed"] is not None and c.get("value") is not None and _close(v["proposed"], c["value"], 1e-6):
            v["proposed"] = None  # "contradicted" with the same value: no usable correction
        verdicts[c["id"]] = v
    return verdicts


# ---------------------------------------------------------------- V2 calculation
V2_SYSTEM = """You write calculations. For each target below, write ONE Python arithmetic expression that
computes it from the available inputs, referring to inputs by their id (e.g. "(c2 - c1) / c1").
Allowed: + - * / ** ( ) numbers, abs, round, min, max, sum, mean. Use only listed input ids.
A percentage may be written as a fraction (no * 100) unless the target says "percent value".

Return JSON only: {"results": [{"id": "<target id>", "expr": "<expression>"}, ...]}"""


def run_v2(model, rec, claims, order, values):
    calcs = [claims[cid] for cid in order if claims[cid]["type"] == "CALC"]
    if not calcs:
        return {}
    verdicts = {}
    # (a) deterministic recompute vs the agent's stated value
    for c in calcs:
        verdicts[c["id"]] = {"flag": False, "nei": False, "proposed": None, "reasons": [],
                             "tokens": 0.0, "latency": 0.0, "recomputed": values.get(c["id"])}
        if c.get("value") is not None and c["id"] in values and not _close(c["value"], values[c["id"]], REL_V2):
            verdicts[c["id"]]["reasons"].append(
                f"stated {c['value']} != recomputed {values[c['id']]:.6g} (arithmetic slip)")
            verdicts[c["id"]]["arith_slip"] = True
    # (b) one call: write each expression independently, values hidden
    inputs = [{"id": cid, "describes": claims[cid].get("question_form") or claims[cid].get("key")}
              for cid in order if claims[cid].get("value") is not None or claims[cid]["type"] == "CALC"]
    targets = [{"id": c["id"], "target": c.get("question_form") or c.get("key"), "unit": c.get("unit"),
                "allowed_inputs": [i["id"] for i in inputs
                                   if i["id"] not in graph.descendants(claims, c["id"]) | {c["id"]}]}
               for c in calcs]

    def val(p):
        for r in p.get("results", []):
            graph.names_in(r.get("expr", ""))

    out, meta = model.call_json(
        f"v2/{rec['id']}", V2_SYSTEM,
        f"QUESTION\n{rec['qa']['question']}\n\nINPUTS\n{json.dumps(inputs)}\n\nCALCULATIONS\n{json.dumps(targets)}",
        validate=val)
    tok, lat = _share(meta, len(calcs))
    res = {r.get("id"): r for r in (out or {}).get("results", [])}
    for c in calcs:
        v = verdicts[c["id"]]
        v["tokens"], v["latency"] = tok, lat
        r = res.get(c["id"])
        expr = (r or {}).get("expr")
        v["indep_expr"] = expr
        if not expr:
            v["nei"] = True
            v["reasons"].append("no independent expression")
            continue
        desc = graph.descendants(claims, c["id"]) | {c["id"]}
        env = {k: x for k, x in values.items() if k not in desc}
        try:
            iv = graph.safe_eval(expr, env)
        except Exception as e:  # noqa: BLE001
            v["nei"] = True
            v["reasons"].append(f"independent expr not evaluable: {e}")
            continue
        v["indep_value"] = iv
        ok, _ = _close_scaled(iv, values[c["id"]], REL_V2)
        if not ok:
            v["flag"] = True
            v["proposed"] = iv
            v["reasons"].append(f"independent expr {expr!r} = {iv:.6g} != {values[c['id']]:.6g}")
    return verdicts


# ---------------------------------------------------------------- V3 re-derivation
V3_SYSTEM = """You are an independent financial analyst. Using ONLY the annual report below (numbered
lines: [t..] text, [r0] table header, [r..] table rows), answer each question with a single number.
Read values exactly as reported (do not rescale: if the table is in millions, answer in millions).
A percentage may be given as a fraction (0.25) or a percent (25). If the report does not contain
what is needed, use null.

Return JSON only: {"results": [{"id": "<id>", "value": <number or null>, "evidence": "<line ids used>"}, ...]}"""


def run_v3(model, rec, report_text, claims, values):
    targets = [c for c in claims.values() if values.get(c["id"]) is not None]
    if not targets:
        return {}
    qs = [{"id": c["id"], "question": c.get("question_form") or c.get("key"), "unit": c.get("unit")}
          for c in targets]

    def val(p):
        ids = {r.get("id") for r in p.get("results", [])}
        miss = {c["id"] for c in targets} - ids
        if miss:
            raise ValueError(f"missing results for {sorted(miss)}")

    out, meta = model.call_json(f"v3/{rec['id']}", V3_SYSTEM,
                                f"REPORT\n{report_text}\n\nQUESTIONS\n{json.dumps(qs)}", validate=val)
    tok, lat = _share(meta, len(targets))
    res = {r.get("id"): r for r in (out or {}).get("results", [])}
    verdicts = {}
    for c in targets:
        r = res.get(c["id"]) or {}
        x = to_number(r.get("value"))
        v = {"flag": False, "nei": False, "proposed": None, "reasons": [], "tokens": tok, "latency": lat,
             "value": x, "evidence": r.get("evidence")}
        if x is None:
            v["nei"] = True
            v["reasons"].append("V3 could not answer")
        else:
            ok, scaled = _close_scaled(x, values[c["id"]], REL_V3)
            if not ok:
                v["flag"] = True
                v["proposed"] = x
                v["reasons"].append(f"re-derived {x:.6g} != {values[c['id']]:.6g}")
            v["via_scale"] = scaled
        verdicts[c["id"]] = v
    return verdicts


# ---------------------------------------------------------------- V4 rules (code only)
CHANGE_WORDS = re.compile(r"\b(change|growth|grow|increase|decrease|decline|rise|fall)\b", re.I)


def _div_parts(expr):
    """For expr like (cA - cB) / cC  ->  ("sub", A, B, C); cD / cC -> ("name", D, None, C)."""
    try:
        t = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None
    if isinstance(t, ast.BinOp) and isinstance(t.op, ast.Div) and isinstance(t.right, ast.Name):
        L = t.left
        if isinstance(L, ast.BinOp) and isinstance(L.op, ast.Sub) and isinstance(L.left, ast.Name) \
                and isinstance(L.right, ast.Name):
            return ("sub", L.left.id, L.right.id, t.right.id)
        if isinstance(L, ast.Name):
            return ("name", L.id, None, t.right.id)
    return None


def run_v4(rec, report_text, claims, order, values):
    q = rec["qa"]["question"]
    rep = report_text + " " + q
    verdicts = {cid: {"flag": False, "nei": False, "proposed": None, "reasons": [], "tokens": 0.0,
                      "latency": 0.0} for cid in claims}
    # 1. scale consistency across operands of + / -
    for cid in order:
        c = claims[cid]
        if c["type"] != "CALC" or not re.search(r"[+\-]", str(c["expr"]).replace("**", "")):
            continue
        scales = {_scale(claims[p].get("unit")) for p in c["depends_on"]} - {None}
        scales.discard("%")
        if len(scales) > 1:
            verdicts[cid]["flag"] = True
            verdicts[cid]["reasons"].append(f"adds/subtracts operands with different scales {sorted(scales)}")
    # 2. period of a FACT must appear in the question or report
    for cid, c in claims.items():
        if c["type"] == "FACT":
            ys = _years(c.get("period"))
            missing = [y for y in ys if y not in rep]
            if missing:
                verdicts[cid]["flag"] = True
                verdicts[cid]["reasons"].append(f"period {missing} not in report or question")
    # 3. percent/relative change must divide by the old value (formula sheet)
    for cid in order:
        c = claims[cid]
        if c["type"] != "CALC" or not CHANGE_WORDS.search(f"{c.get('text')} {c.get('key')} {c.get('question_form')}"):
            continue
        p = _div_parts(str(c["expr"]))
        if not p:
            continue
        kind, a, b, den = p
        if kind == "name" and a in claims and claims[a]["type"] == "CALC":
            sub = _div_parts(f"({claims[a]['expr']}) / x")
            if sub and sub[0] == "sub":
                _, a, b, _ = sub
            else:
                continue
        elif kind == "name":
            continue
        if den == a and b is not None:
            verdicts[cid]["flag"] = True
            verdicts[cid]["reasons"].append(f"relative change divides by the new value {a}, not the old value {b}")
    # 4. sign must match the wording of the claim
    for cid, c in claims.items():
        x = values.get(cid)
        if x is None or c["type"] != "CALC":
            continue
        t = _norm(c.get("text"))
        if re.search(r"\b(decreas|declin|fell|drop|lower)", t) and x > 0 and "change" in _norm(c.get("key")):
            verdicts[cid]["flag"] = True
            verdicts[cid]["reasons"].append("text says decrease but value is positive")
        if re.search(r"\b(increas|rose|grew|higher)", t) and x < 0:
            verdicts[cid]["flag"] = True
            verdicts[cid]["reasons"].append("text says increase but value is negative")
    # 5. the same key must not carry two different values
    seen = {}
    for cid in order:
        k, x = claims[cid].get("key"), values.get(cid)
        if k and x is not None:
            if k in seen and not _close(seen[k][1], x, 1e-6):
                for z in (cid, seen[k][0]):
                    verdicts[z]["flag"] = True
                    verdicts[z]["reasons"].append(f"key {k} has two different values")
            seen.setdefault(k, (cid, x))
    return verdicts


# ---------------------------------------------------------------- V3-Q: re-derive from the ORIGINAL question
V3Q_SYSTEM = """You are an independent financial analyst. Using ONLY the annual report below (numbered
lines: [t..] text, [r0] table header, [r..] table rows), answer the question with a single number.
Work it out step by step internally, then return the final number only.
A percentage may be given as a fraction (0.25) or a percent (25).

Return JSON only: {"answer": <number or null>, "formula": "<the calculation you used, in words>"}"""


def run_v3q(model, rec, report_text, final_id, values):
    """Answer-level check: a different model family answers the original question (not the agent's
    rephrased question_form). Tests whether checker independence must include problem interpretation."""
    out, meta = model.call_json(f"v3q/{rec['id']}", V3Q_SYSTEM,
                                f"REPORT\n{report_text}\n\nQUESTION\n{rec['qa']['question']}")
    x = to_number((out or {}).get("answer"))
    tok = (meta["tokens_in"] + meta["tokens_out"]) if meta else 0
    v = {"flag": False, "nei": False, "proposed": None, "reasons": [], "tokens": float(tok),
         "latency": meta["latency"] if meta else 0.0, "value": x, "formula": (out or {}).get("formula")}
    cur = values.get(final_id)
    if x is None or cur is None:
        v["nei"] = True
        v["reasons"].append("V3-Q could not answer")
    else:
        ok, scaled = _close_scaled(x, cur, REL_V3)
        v["via_scale"] = scaled
        if not ok:
            v["flag"] = True
            v["proposed"] = x
            v["reasons"].append(f"original-question answer {x:.6g} != agent answer {cur:.6g}")
    return {final_id: v}
