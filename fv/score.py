"""Answer matching and FinQA gold-program execution (for pre-labels)."""
import re

from .graph import to_number


def match(pred, gold, cfg):
    """(correct, via_percent_scale). Tolerance: |pred-gold| <= max(rel*|gold|, abs)."""
    if pred is None:
        return False, False
    s = cfg["scoring"]

    def close(a, b):
        return abs(a - b) <= max(s["rel_tol"] * abs(b), s["abs_tol"])

    if close(pred, gold):
        return True, False
    if s.get("allow_percent_scale") and gold != 0 and (close(pred, gold * 100) or close(pred, gold / 100)):
        return True, True
    return False, False


def match_any(pred, accept, cfg):
    """Correct if pred matches any audited acceptable answer."""
    hits = [match(pred, a, cfg) for a in accept]
    ok = [h for h in hits if h[0]]
    return (True, all(h[1] for h in ok)) if ok else (False, False)


def _table_row(rec, name):
    name = name.strip().lower()
    for row in rec["table"]:
        if row and row[0].strip().lower() == name:
            return [x for x in (to_number(c) for c in row[1:]) if x is not None]
    return None


def program_values(rec):
    """Execute the gold FinQA program; returns the list of step results (or None)."""
    prog = rec["qa"]["program"]
    steps = re.findall(r"(\w+)\(([^)]*)\)", prog)
    res = []

    def arg(a):
        a = a.strip()
        if a.startswith("#"):
            return res[int(a[1:])]
        if a.startswith("const_"):
            c = a[6:]
            return -1.0 if c == "m1" else float(c)
        return to_number(a)

    try:
        for op, args in steps:
            parts = [p.strip() for p in args.split(",")]
            if op.startswith("table_"):
                row = _table_row(rec, parts[0])
                if not row:
                    return None
                f = {"table_sum": sum, "table_average": lambda r: sum(r) / len(r),
                     "table_max": max, "table_min": min}[op]
                res.append(float(f(row)))
                continue
            a, b = arg(parts[0]), arg(parts[1])
            res.append({"add": a + b, "subtract": a - b, "multiply": a * b,
                        "divide": a / b if b else float("nan"), "exp": a ** b,
                        "greater": float(a > b)}[op])
    except Exception:  # noqa: BLE001
        return None
    return res


def gold_numbers(rec):
    """Every number that appears in the gold program (operands + step results)."""
    vals = program_values(rec) or []
    prog = re.sub(r"#\d+|const_\w+", " ", rec["qa"]["program"])
    operands = [to_number(x) for x in re.findall(r"-?\d[\d,]*\.?\d*", prog)]
    return [v for v in vals + operands if v is not None]
