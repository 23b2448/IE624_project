"""System 1 (baseline) and System 2 (tool-using agent: claim graph + Python executor)."""
from . import graph

BASELINE_SYSTEM = """You are a financial analyst answering a question about one company's annual report.
Use only the report provided. Return JSON only:
{"answer": <number>, "justification": "<one or two sentences>"}
The answer must be a plain number (no units, no % sign, no commas)."""

AGENT_SYSTEM = """You are a careful financial research agent. You answer a question about one company's
annual report by writing a claim graph that a Python calculator then executes.

The report is given as numbered lines: [t1], [t2] ... are text sentences, [r0] is the table header,
[r1], [r2] ... are table rows with cells separated by " | ".

Write every step of your reasoning as a claim:
- FACT: one number read directly from the report. Copy the number exactly as written there
  (do not rescale it; "$ 1,234" -> 1234, "5.2%" -> 5.2, "(12)" -> -12). Give the line id it was
  read from in source_ref.
- CALC: one arithmetic step. expr is a Python expression over earlier claim ids, e.g. "c2 - c1"
  or "(c2 - c1) / c1". Allowed: + - * / ** ( ) numbers, abs, round, min, max, sum, mean.
  Put every parent claim used in expr in depends_on. value is what you expect expr to give.
- CONCLUSION: a short interpretive statement (rarely needed for these questions); value may be null.

Fields for every claim:
  id            "c1", "c2", ... in the order written
  type          "FACT" | "CALC" | "CONCLUSION"
  key           metric_period in snake_case, e.g. "net_revenue_2015", "pct_change_net_revenue_2014_2015"
  text          the claim as one sentence
  value         number (or null for CONCLUSION)
  unit          e.g. "USD millions", "%", "ratio", "shares thousands"
  period        e.g. "2015", "2014-2015", "Q4 2016"
  source_ref    line id for FACT claims ("t3", "r2"); null otherwise
  depends_on    list of parent claim ids ([] for FACT)
  expr          Python expression for CALC; null otherwise
  question_form the claim as a question with the value hidden, answerable from the report alone,
                e.g. "What was net revenue in 2015, in millions?" or
                "What is the percentage change in net revenue from 2014 to 2015?"
  confidence    your confidence that this claim is correct, 0 to 1

Then name the claim that answers the question in final_claim.
If the question asks for a percentage, the final value may be a fraction (0.25) or a percent (25);
say which in its unit. Keep the graph minimal: only the facts and steps the answer needs.

Return JSON only:
{"claims": [ ... ], "final_claim": "cN"}

Example (illustrative numbers):
Question: what was the percentage change in revenue from 2018 to 2019?
{"claims": [
 {"id":"c1","type":"FACT","key":"revenue_2018","text":"Revenue in 2018 was 120 million.","value":120,
  "unit":"USD millions","period":"2018","source_ref":"r2","depends_on":[],"expr":null,
  "question_form":"What was revenue in 2018, in millions?","confidence":0.95},
 {"id":"c2","type":"FACT","key":"revenue_2019","text":"Revenue in 2019 was 150 million.","value":150,
  "unit":"USD millions","period":"2019","source_ref":"r2","depends_on":[],"expr":null,
  "question_form":"What was revenue in 2019, in millions?","confidence":0.95},
 {"id":"c3","type":"CALC","key":"revenue_change_2018_2019","text":"Revenue rose by 30 million.","value":30,
  "unit":"USD millions","period":"2018-2019","source_ref":null,"depends_on":["c1","c2"],"expr":"c2 - c1",
  "question_form":"By how much did revenue change from 2018 to 2019, in millions?","confidence":0.9},
 {"id":"c4","type":"CALC","key":"pct_change_revenue_2018_2019","text":"Revenue grew 25%.","value":0.25,
  "unit":"ratio","period":"2018-2019","source_ref":null,"depends_on":["c1","c3"],"expr":"c3 / c1",
  "question_form":"What was the percentage change in revenue from 2018 to 2019?","confidence":0.9}],
 "final_claim":"c4"}"""


def user_prompt(report_text, question):
    return f"REPORT\n{report_text}\n\nQUESTION\n{question}"


def run_baseline(model, rec, report_text):
    def val(p):
        if graph.to_number(p.get("answer")) is None:
            raise ValueError("'answer' must be a number")
    out, meta = model.call_json(f"baseline/{rec['id']}", BASELINE_SYSTEM,
                                user_prompt(report_text, rec["qa"]["question"]), validate=val)
    ans = graph.to_number(out.get("answer")) if out else None
    return {"answer": ans, "raw": out, "meta": meta}


def run_agent(model, rec, report_text, lines):
    holder = {}

    def val(p):
        by_id, order, final = graph.validate(p, set(lines))
        vals = graph.execute(by_id, order)
        if final not in vals:
            raise ValueError(f"final claim {final} has no numeric value")
        holder.update(by_id=by_id, order=order, final=final, vals=vals)

    out, meta = model.call_json(f"agent/{rec['id']}", AGENT_SYSTEM,
                                user_prompt(report_text, rec["qa"]["question"]), validate=val)
    if out is None:
        return {"answer": None, "failed": True, "raw": None, "meta": meta}
    by_id, order, final, vals = holder["by_id"], holder["order"], holder["final"], holder["vals"]
    slips = [cid for cid, c in by_id.items() if c["type"] == "CALC" and c["value"] is not None
             and abs(c["value"] - vals[cid]) > max(1e-6, 0.005 * abs(vals[cid]))]
    return {"answer": vals[final], "failed": False, "claims": by_id, "order": order,
            "final": final, "values": vals, "arith_slips": slips, "raw": out, "meta": meta}
