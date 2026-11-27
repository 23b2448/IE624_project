"""Claim graph: validation, a safe expression evaluator and topological recompute.

This is the agent's python_calc tool: CALC claims carry a Python expression over
their parent claim ids, and the executor evaluates them in dependency order.
"""
import ast
import math
import re

TYPES = {"FACT", "CALC", "CONCLUSION"}
FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum,
         "mean": lambda *a: sum(a) / len(a), "avg": lambda *a: sum(a) / len(a)}
_BIN = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
        ast.Pow: lambda a, b: a ** b}


class GraphError(ValueError):
    pass


def names_in(expr):
    try:
        tree = ast.parse(str(expr), mode="eval")
    except SyntaxError as e:
        raise GraphError(f"expr does not parse: {expr!r} ({e.msg})")
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id not in FUNCS}


def safe_eval(expr, env):
    """Evaluate arithmetic over numbers and names in env. Nothing else is allowed."""
    tree = ast.parse(str(expr), mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise GraphError(f"unknown name {n.id!r} in expr {expr!r}")
            return float(env[n.id])
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in FUNCS and not n.keywords:
            return float(FUNCS[n.func.id](*[ev(a) for a in n.args]))
        raise GraphError(f"disallowed syntax in expr {expr!r}: {type(n).__name__}")

    try:
        v = ev(tree)
    except ZeroDivisionError:
        raise GraphError(f"division by zero in expr {expr!r}")
    if not math.isfinite(v):
        raise GraphError(f"non-finite result for expr {expr!r}")
    return v


def to_number(v):
    """Parse numbers like '1,234.5', '(12)', '5.2%', '$ 3' into float; None if not numeric."""
    if v is None:
        return None
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace(",", "").replace("$", "").replace("%", "").strip()
    neg = s.startswith("(") and s.endswith(")")
    s = s.strip("()").strip()
    try:
        x = float(s)
    except ValueError:
        m = re.search(r"-?\d+(\.\d+)?", s)
        if not m:
            return None
        x = float(m.group())
    return -x if neg else x


def validate(out, line_ids=None):
    """Check the agent's JSON. Returns (claims_by_id, order, final_id). Raises GraphError."""
    claims = out.get("claims")
    if not isinstance(claims, list) or not claims:
        raise GraphError("output has no 'claims' list")
    by_id = {}
    for c in claims:
        cid = str(c.get("id", "")).strip()
        if not re.fullmatch(r"c\d+", cid):
            raise GraphError(f"claim id {cid!r} must look like c1, c2, ...")
        if cid in by_id:
            raise GraphError(f"duplicate claim id {cid}")
        t = str(c.get("type", "")).upper()
        if t not in TYPES:
            raise GraphError(f"{cid}: type must be FACT, CALC or CONCLUSION")
        c["type"] = t
        c["id"] = cid
        c["depends_on"] = [str(d) for d in (c.get("depends_on") or [])]
        c["value"] = to_number(c.get("value"))
        by_id[cid] = c
    for cid, c in by_id.items():
        if c["type"] != "CALC":
            for d in c["depends_on"]:
                if d not in by_id:
                    raise GraphError(f"{cid} depends on unknown claim {d}")
        if c["type"] == "CALC":
            if not c.get("expr"):
                raise GraphError(f"{cid} is CALC but has no expr")
            used = names_in(c["expr"])
            for u in used:
                if u not in by_id:
                    raise GraphError(f"{cid} expr refers to unknown claim {u}")
            # Report 4.4: depends_on is taken from the claims referenced in expr.
            stated = set(c["depends_on"])
            c["depends_on"] = sorted(used, key=lambda x: int(x[1:]))
            c["depends_mismatch"] = stated != used
        if c["type"] == "FACT":
            if c["value"] is None:
                raise GraphError(f"{cid} is FACT but has no numeric value")
            ref = str(c.get("source_ref") or "").strip().strip("[]")
            if not ref:
                raise GraphError(f"{cid} is FACT but has no source_ref")
            c["source_ref"] = ref
            if line_ids is not None and ref not in line_ids:
                raise GraphError(f"{cid} source_ref {ref!r} is not a line id of the report")
    order = topo(by_id)
    final = str(out.get("final_claim", "")).strip()
    if final not in by_id:
        raise GraphError(f"final_claim {final!r} is not a claim id")
    return by_id, order, final


def topo(by_id):
    order, state = [], {}

    def visit(cid):
        if state.get(cid) == 1:
            raise GraphError(f"cycle through {cid}")
        if state.get(cid) == 2:
            return
        state[cid] = 1
        for d in by_id[cid]["depends_on"]:
            visit(d)
        state[cid] = 2
        order.append(cid)

    for cid in by_id:
        visit(cid)
    return order


def execute(by_id, order, overrides=None):
    """Values of every numeric claim. FACT values come from the claim; CALC values are
    recomputed from expr. An override (a verifier's corrected value) replaces a claim's
    value of any type, and its descendants are recomputed from it. Returns {id: value}."""
    overrides = overrides or {}
    vals = {}
    for cid in order:
        c = by_id[cid]
        if cid in overrides:
            vals[cid] = float(overrides[cid])
        elif c["type"] == "CALC":
            vals[cid] = safe_eval(c["expr"], vals)
        elif c["value"] is not None:
            vals[cid] = c["value"]
    return vals


def descendants(by_id, cid):
    kids = {k: [] for k in by_id}
    for k, c in by_id.items():
        for d in c["depends_on"]:
            kids[d].append(k)
    seen, stack = set(), [cid]
    while stack:
        for k in kids[stack.pop()]:
            if k not in seen:
                seen.add(k)
                stack.append(k)
    return seen
