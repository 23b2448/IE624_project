"""A fake model for offline end-to-end tests: builds plausible JSON from FinQA gold programs,
with deliberate errors on some questions so that every code path (graph failures, wrong
answers, flags, corrections) is exercised without any API call."""
import json
import random
import re

from fv.data import render
from fv.graph import to_number
from fv.score import program_values


class Fake:
    def __init__(self, recs, err_rate=0.35, seed=0):
        self.recs = {r["id"]: r for r in recs}
        self.err_rate = err_rate
        self.seed = seed
        self.calls = 0

    def _rng(self, qid, salt=""):
        return random.Random(f"{self.seed}|{qid}|{salt}")

    def gold_graph(self, rec):
        _, lines = render(rec)
        steps = re.findall(r"(\w+)\(([^)]*)\)", rec["qa"]["program"])
        claims, step_ids, n = [], [], 0
        opsym = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "exp": "**"}
        vals = program_values(rec) or []
        for si, (op, args) in enumerate(steps):
            parts = [p.strip() for p in args.split(",")]
            if op.startswith("table_") or op not in opsym:
                n += 1
                claims.append({"id": f"c{n}", "type": "FACT", "key": f"table_{si}", "text": "table aggregate",
                               "value": vals[si] if si < len(vals) else 0, "unit": "", "period": "",
                               "source_ref": "r1", "depends_on": [], "expr": None,
                               "question_form": f"What is {op} of {parts[0]}?", "confidence": 0.7})
                step_ids.append(f"c{n}")
                continue
            refs = []
            for a in parts[:2]:
                if a.startswith("#"):
                    refs.append(step_ids[int(a[1:])])
                elif a.startswith("const_"):
                    refs.append("-1" if a == "const_m1" else a[6:])
                else:
                    n += 1
                    v = to_number(a)
                    src = next((lid for lid, t in lines.items() if a.replace(",", "") in t.replace(",", "")), "t1")
                    claims.append({"id": f"c{n}", "type": "FACT", "key": f"fact_{n}", "text": f"value {a}",
                                   "value": v, "unit": "USD millions", "period": "", "source_ref": src,
                                   "depends_on": [], "expr": None,
                                   "question_form": f"What is the value reported as {a}?", "confidence": 0.9})
                    refs.append(f"c{n}")
            n += 1
            expr = f"{refs[0]} {opsym[op]} {refs[1]}"
            claims.append({"id": f"c{n}", "type": "CALC", "key": f"calc_{n}", "text": f"step {si}",
                           "value": vals[si] if si < len(vals) else None, "unit": "", "period": "",
                           "source_ref": None, "depends_on": [r for r in refs if r.startswith("c")],
                           "expr": expr, "question_form": f"What is step {si} of the calculation?",
                           "confidence": 0.8})
            step_ids.append(f"c{n}")
        return {"claims": claims, "final_claim": step_ids[-1]}

    def __call__(self, role, tag, system, user):
        self.calls += 1
        kind, qid = tag.split("/", 1)
        qid = qid.split("|")[0]
        rec = self.recs[qid]
        rng = self._rng(qid, kind)
        gold = float(rec["qa"]["exe_ans"])
        bad = self._rng(qid).random() < self.err_rate
        if kind == "baseline":
            ans = gold * (1.3 if rng.random() < 0.5 else 1) if bad else gold
            return json.dumps({"answer": ans, "justification": "fake"}), 900, 40
        if kind == "agent":
            g = self.gold_graph(rec)
            if "rejected" not in user and rng.random() < 0.1:
                return "not json at all", 1200, 10          # exercises the retry path
            if bad:
                facts = [c for c in g["claims"] if c["type"] == "FACT"]
                if facts:
                    c = rng.choice(facts)
                    c["value"] = c["value"] * (1000 if rng.random() < 0.5 else 1.1)
            return json.dumps(g), 1500, 600
        if kind == "v1":
            out = json.loads(re.search(r"CLAIMS\n(.*)", user, re.S).group(1))
            res = []
            g = {c["id"]: c for c in self.gold_graph(rec)["claims"]}
            _, lines = render(rec)
            for c in out:
                gv = g.get(c["id"], {}).get("value")
                ok = gv is not None and c["value"] is not None and abs(gv - c["value"]) < 1e-6
                ref = c.get("source_ref") or "t1"
                res.append({"id": c["id"], "span": lines.get(ref, "")[:120], "line": ref,
                            "metric": c.get("key", ""), "period": c.get("period", ""),
                            "unit_scale": c.get("unit", ""),
                            "verdict": "Supported" if ok else "Contradicted",
                            "proposed_value": gv})
            return json.dumps({"results": res}), 1400, 300
        if kind == "v2":
            out = json.loads(re.search(r"CALCULATIONS\n(.*)", user, re.S).group(1))
            g = {c["id"]: c for c in self.gold_graph(rec)["claims"]}
            return json.dumps({"results": [{"id": c["id"], "expr": g.get(c["id"], {}).get("expr") or "0"}
                                           for c in out]}), 500, 100
        if kind == "v3":
            qs = json.loads(re.search(r"QUESTIONS\n(.*)", user, re.S).group(1))
            g = {c["id"]: c for c in self.gold_graph(rec)["claims"]}
            vals = program_values(rec) or []
            res = []
            for q in qs:
                gc = g.get(q["id"])
                v = gc["value"] if gc and gc["value"] is not None else (vals[-1] if vals else None)
                if rng.random() < 0.1:
                    v = None
                res.append({"id": q["id"], "value": v, "evidence": "r1"})
            return json.dumps({"results": res}), 1500, 300
        if kind == "v3q":
            ans = gold if rng.random() < 0.8 else gold * 1.5
            return json.dumps({"answer": ans, "formula": "fake"}), 1500, 200
        if kind == "v4":
            return json.dumps({"ok": True, "reason": "fake"}), 200, 20
        raise ValueError(tag)
