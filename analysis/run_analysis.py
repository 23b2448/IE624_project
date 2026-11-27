"""Cached-data analysis layer: abstention, confidence-escalation check, verifier disagreement.

    python -m analysis.run_analysis [--split test]

Reads the existing outputs (out/<split>/s1.json, s2.json, verdicts.json) and the
frozen sample; writes only to out/analysis/<split>/. Makes no model calls and
never writes to out/<split>/ or cache/.
"""
import argparse
import json
import os

import numpy as np

from fv import graph, load_config
from fv.data import gold, load_sample
from fv.replay import CHECKS, PRIORITY, configs, resolve
from fv.score import match_any
from fv.stages import boot_ci

from .core import (boot_aurc_gain, boot_selective, counterfactual_answer, kappa_binary, positions,
                   risk_coverage, selective)

CASCADE = "cascade: V1/V2+V4, then V3"
VERIFY_ALL = "all four (verify-all)"


def _load(p):
    with open(p) as f:
        return json.load(f)


# ------------------------------------------------------------------ shared state
def load_state(cfg, split):
    """Re-score S1/S2 in memory exactly as `run.py score` does and replay every config."""
    d = os.path.join(cfg["out_dir"], split)
    s1, s2 = _load(os.path.join(d, "s1.json")), _load(os.path.join(d, "s2.json"))
    ver = _load(os.path.join(d, "verdicts.json"))
    recs = {r["id"]: r for r in load_sample(cfg, split)}
    for rows in (s1, s2):
        for q in rows:
            g = gold(recs[q["qid"]])
            q["accept"], q["gold_status"] = g["accept"], g["status"]
            q["correct"], _ = match_any(q["pred"], g["accept"], cfg)
    qids = [q["qid"] for q in s2 if q.get("gold_status") != "ill_posed"]
    byq = {q["qid"]: q for q in s2}
    c1 = {q["qid"]: int(q["correct"]) for q in s1}
    c2 = {q["qid"]: int(q["correct"]) for q in s2}
    out = {}
    for name, (checks, casc) in configs().items():
        oc = {}
        for q in s2:
            if q["failed"] or q["qid"] not in ver:
                oc[q["qid"]] = {"correct": c2[q["qid"]], "answer": q["pred"], "tokens": 0.0,
                                "corrections": [], "unresolved": [], "escalated": [], "failed": True}
                continue
            r = resolve(q, ver[q["qid"]], checks, casc)
            oc[q["qid"]] = {"correct": int(match_any(r["answer"], q["accept"], cfg)[0]), "failed": False, **r}
        out[name] = oc
    return {"cfg": cfg, "qids": qids, "s2": byq, "ver": ver, "c1": c1, "c2": c2, "outcomes": out,
            "base_tok": {q["qid"]: q["meta"]["tokens_in"] + q["meta"]["tokens_out"] for q in s1},
            "agent_tok": {q["qid"]: q["meta"]["tokens_in"] + q["meta"]["tokens_out"] for q in s2}}


def ok(st, qid, ans):
    return int(match_any(ans, st["s2"][qid]["accept"], st["cfg"])[0])


# ------------------------------------------------------------------ 1. abstention
def question_signals(st, qid):
    """Doubt signals for one question after the cascade (S3)."""
    q, r = st["s2"][qid], st["outcomes"][CASCADE][qid]
    if r["failed"] or r.get("answer") is None:
        return {"no_answer": True, "unresolved": False, "corrected": False, "v3_residual": False,
                "doubt_count": None, "extra_v3_tokens": 0.0}
    ver = st["ver"][qid]
    overrides = {c["claim"]: c["new"] for c in r["corrections"]}
    final_vals = graph.execute(q["claims"], q["order"], overrides)
    pos = positions(q, ver, final_vals)
    v3_res = any(p.get("V3", {}).get("pos") == "flag" for p in pos.values())
    doubt = sum(1 for p in pos.values() for v in p.values() if v["pos"] != "pass")
    extra = sum(ver["V3"][cid]["tokens"] for cid in q["claims"]
                if cid in ver.get("V3", {}) and cid not in r["escalated"])
    return {"no_answer": False, "unresolved": bool(r["unresolved"]), "corrected": bool(r["corrections"]),
            "v3_residual": v3_res, "doubt_count": doubt, "extra_v3_tokens": float(extra)}


POLICIES = {
    # name: (description, abstain-if function over signals, needs V3 on all claims)
    "P0 S3, always answer": ("no abstention (S3 as reported)", lambda s: False, False),
    "P1 abstain if unresolved": ("no final answer, or the cascade left a doubted claim uncorrected",
                                 lambda s: s["no_answer"] or s["unresolved"], False),
    "P2 + V3 residual disagreement": ("P1, or V3's independent value still disagrees with a final claim value",
                                      lambda s: s["no_answer"] or s["unresolved"] or s["v3_residual"], True),
    "P3 + any correction": ("P2, or the cascade changed any claim",
                            lambda s: s["no_answer"] or s["unresolved"] or s["v3_residual"] or s["corrected"], True),
}


def abstention(st):
    qids = st["qids"]
    sig = {k: question_signals(st, k) for k in qids}
    c3 = [st["outcomes"][CASCADE][k]["correct"] for k in qids]
    c1 = [st["c1"][k] for k in qids]
    c2 = [st["c2"][k] for k in qids]
    casc_tok = np.mean([st["outcomes"][CASCADE][k]["tokens"] for k in qids])
    rows = {}
    for name, (desc, rule, needs_v3) in POLICIES.items():
        ans = [0 if rule(sig[k]) else 1 for k in qids]
        if name.startswith("P0"):
            ans = [1] * len(qids)
        r = selective(c3, ans)
        r.update(boot_selective(c3, ans, c3))
        a = np.asarray(ans, bool)
        r["S1_on_answered"] = float(np.mean(np.asarray(c1)[a])) if a.any() else float("nan")
        r["S2_on_answered"] = float(np.mean(np.asarray(c2)[a])) if a.any() else float("nan")
        r["S3_on_abstained"] = float(np.mean(np.asarray(c3)[~a])) if (~a).any() else float("nan")
        r["verification_tokens_per_q"] = float(casc_tok + (np.mean([sig[k]["extra_v3_tokens"] for k in qids])
                                                           if needs_v3 else 0.0))
        r["description"] = desc
        r["abstained_qids"] = [k for k, x in zip(qids, ans) if not x]
        rows[name] = r
    # risk-coverage curves
    lvl = [2 if (sig[k]["no_answer"] or sig[k]["unresolved"]) else (1 if sig[k]["corrected"] else 0) for k in qids]
    big = 1 + max(s["doubt_count"] or 0 for s in sig.values())
    doubt = [big if sig[k]["doubt_count"] is None else sig[k]["doubt_count"] for k in qids]
    curve_a, aurc_a = risk_coverage(c3, lvl)
    curve_b, aurc_b = risk_coverage(c3, doubt)
    gain_a, gain_b = boot_aurc_gain(c3, lvl), boot_aurc_gain(c3, doubt)
    wrong = [k for k, x in zip(qids, c3) if not x]
    wrong_signals = {k: {s: v for s, v in sig[k].items() if s != "extra_v3_tokens"} for k in wrong}
    # the best possible AURC for this accuracy (answer all correct ones first) as a yardstick
    _, aurc_opt = risk_coverage(c3, [1 - x for x in c3])
    systems = {name: dict(zip(("accuracy", "ci_lo", "ci_hi"), boot_ci(c)))
               for name, c in (("S1", c1), ("S2", c2), ("S3", c3))}
    return {"n": len(qids), "signals": sig, "policies": rows, "systems_full_coverage": systems,
            "curves": {"cascade signals (no extra cost)": {"points": curve_a, "aurc": aurc_a, "gain_vs_random": gain_a},
                       "doubt count over all cached checks": {"points": curve_b, "aurc": aurc_b,
                                                              "gain_vs_random": gain_b}},
            "wrong_answers": wrong_signals,
            "aurc_random": 1 - float(np.mean(c3)), "aurc_oracle": aurc_opt}


# ------------------------------------------------------------------ 2. confidence check
def confidence_check(st):
    vals = [c.get("confidence") for k in st["qids"] if not st["s2"][k]["failed"]
            for c in st["s2"][k]["claims"].values()]
    distinct = sorted({v for v in vals if v is not None})
    usable = len(distinct) > 1
    return {"claims": len(vals), "missing": sum(v is None for v in vals), "distinct_values": distinct,
            "usable": usable,
            "decision": ("replay thresholds" if usable else
                         "skipped: every claim carries the same self-reported confidence, so any "
                         "threshold escalates either all claims (= V3 on everything) or none (= S2); "
                         "no ranking exists to replay, and none was invented")}


# ------------------------------------------------------------------ 3. verifier disagreement
PAIRS = [("V1", "V3"), ("V1", "V4"), ("V2", "V3"), ("V2", "V4"), ("V3", "V4"), ("V1", "V2")]


def _effect(st, qid, cid, value):
    """Answer-level effect of replacing only claim cid by value, versus the agent's answer."""
    q = st["s2"][qid]
    before = ok(st, qid, q["pred"])
    new = counterfactual_answer(q, cid, value)
    after = ok(st, qid, new)
    if new is not None and q["pred"] is not None and abs(new - q["pred"]) <= 1e-9 * max(1, abs(q["pred"])):
        return "no answer change"
    return {(0, 1): "fixes", (1, 0): "breaks", (0, 0): "still wrong", (1, 1): "still right"}[(before, after)]


def disagreement(st):
    qids = [k for k in st["qids"] if not st["s2"][k]["failed"]]
    pos = {k: positions(st["s2"][k], st["ver"][k]) for k in qids}
    pairs = {}
    for x, y in PAIRS:
        both = [(k, cid, p[x]["pos"], p[y]["pos"]) for k in qids for cid, p in pos[k].items()
                if x in p and y in p]
        table = {}
        for *_, a, b in both:
            table[f"{a}/{b}"] = table.get(f"{a}/{b}", 0) + 1
        dx = [int(a != "pass") for *_, a, _ in both]
        dy = [int(b != "pass") for *_, b in both]
        fx = [int(a == "flag") for *_, a, _ in both]
        fy = [int(b == "flag") for *_, b in both]
        pairs[f"{x}-{y}"] = {
            "claims": len(both), "table": table,
            "agree_doubt": (sum(a == b for a, b in zip(dx, dy)) / len(both)) if both else float("nan"),
            "kappa_doubt": kappa_binary(dx, dy), "kappa_flag": kappa_binary(fx, fy),
            "disagree_cases": [{"qid": k, "claim": cid, x: a, y: b} for k, cid, a, b in both
                               if (a == "pass") != (b == "pass")]}
    # per-check: answer-level effect of each proposed correction applied alone
    per_check = {c: {} for c in CHECKS}
    for k in qids:
        for cid, p in pos[k].items():
            for chk, v in p.items():
                if v["pos"] == "flag" and v["proposed"] is not None:
                    e = _effect(st, k, cid, v["proposed"])
                    per_check[chk][e] = per_check[chk].get(e, 0) + 1
                elif v["pos"] != "pass":
                    tag = f"{v['pos']} (no value); S2 answer {'right' if st['c2'][k] else 'wrong'}"
                    per_check[chk][tag] = per_check[chk].get(tag, 0) + 1
    # disagreements in which exactly one check proposes a value and the other passes
    who_right = {}
    for name, pr in pairs.items():
        x, y = name.split("-")
        tally = {}
        for case in pr["disagree_cases"]:
            k, cid = case["qid"], case["claim"]
            flagger = x if case[x] != "pass" else y
            v = pos[k][cid][flagger]
            if v["pos"] != "flag" or v["proposed"] is None:
                tag = "flagger gave no value"
            else:
                e = _effect(st, k, cid, v["proposed"])
                tag = {"fixes": f"{flagger} flag correct (its value fixes the answer)",
                       "breaks": f"{flagger} flag wrong (its value breaks a correct answer)",
                       "still wrong": "neither (answer wrong either way)",
                       "still right": "no answer-level difference",
                       "no answer change": "no answer-level difference"}[e]
            tally[tag] = tally.get(tag, 0) + 1
        who_right[name] = tally
    # priority rule: claims where two or more checks propose different values
    conflicts = []
    for k in qids:
        for cid, p in pos[k].items():
            props = [(c, v["proposed"]) for c, v in p.items() if v["pos"] == "flag" and v["proposed"] is not None]
            if len(props) < 2:
                continue
            distinct = {round(x, 6) for _, x in props}
            props.sort(key=lambda t: PRIORITY.index(t[0]) if t[0] in PRIORITY else 9)
            conflicts.append({"qid": k, "claim": cid, "agree": len(distinct) == 1,
                              "proposals": {c: x for c, x in props}, "chosen": props[0][0],
                              "effects": {c: _effect(st, k, cid, x) for c, x in props}})
    # cascade arbitration: a first-stage check doubts a claim and V3 decides
    first_stage = {"FACT": ("V1", "V4"), "CONCLUSION": ("V1", "V4"), "CALC": ("V2", "V4")}
    arbitration = []
    for k in qids:
        q = st["s2"][k]
        for cid, p in pos[k].items():
            doubters = [c for c in first_stage[q["claims"][cid]["type"]] if c in p and p[c]["pos"] != "pass"]
            if not doubters or "V3" not in p:
                continue
            v3 = p["V3"]
            alt = [(c, p[c]["proposed"]) for c in doubters if p[c]["proposed"] is not None]
            alt_eff = {c: _effect(st, k, cid, x) for c, x in alt}
            if v3["pos"] == "flag" and v3["proposed"] is not None:
                e = _effect(st, k, cid, v3["proposed"])
                verdict = {"fixes": "V3 correction right", "breaks": "V3 correction harmful",
                           "still wrong": "V3 correction does not help", "still right": "no difference",
                           "no answer change": "no difference"}[e]
            elif v3["pos"] == "pass":
                if any(e == "fixes" for e in alt_eff.values()):
                    verdict = "V3 overrule harmful (first-stage value would fix)"
                elif st["c2"][k]:
                    verdict = "V3 overrule right (answer already correct)"
                else:
                    verdict = "V3 overrule, answer wrong either way"
            else:
                verdict = "V3 not enough information"
            arbitration.append({"qid": k, "claim": cid, "doubted_by": doubters, "V3": v3["pos"],
                                "first_stage_effects": alt_eff, "verdict": verdict})
    arb_tally = {}
    for a in arbitration:
        arb_tally[a["verdict"]] = arb_tally.get(a["verdict"], 0) + 1
    # question-level decisions of the two full replays versus S2
    flips = {}
    for cfgname in (CASCADE, VERIFY_ALL, "V3 only"):
        rows = []
        for k in st["qids"]:
            a, b = st["c2"][k], st["outcomes"][cfgname][k]["correct"]
            if a != b:
                rows.append({"qid": k, "S2": a, "after": b,
                             "by": sorted({c["by"] for c in st["outcomes"][cfgname][k]["corrections"]})})
        flips[cfgname] = {"helped": sum(r["after"] for r in rows), "harmed": sum(1 - r["after"] for r in rows),
                          "cases": rows}
    return {"questions": len(qids), "claims": sum(len(p) for p in pos.values()), "pairs": pairs,
            "per_check_effect": per_check, "who_was_right": who_right, "priority_conflicts": conflicts,
            "cascade_arbitration": arbitration, "cascade_arbitration_tally": arb_tally,
            "flips_vs_S2": flips}


# ------------------------------------------------------------------ outputs
def pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def write_markdown(ab, cc, dg, path):
    L = ["# Cached-data analyses (no model calls)", "",
         f"Test questions: n = {ab['n']} (ill-posed question excluded, as in the main results).", "",
         "## 1. Abstention", "",
         "| Policy | Coverage [95% CI] | Answered | Selective acc. [95% CI] | Δ vs S3 full [95% CI] | "
         "S1 / S2 on answered | S3 on abstained | Verif. tok/q |", "|---|---|---|---|---|---|---|---|"]
    for name, r in ab["policies"].items():
        L.append(f"| {name} | {pct(r['coverage'])} [{pct(r['coverage_ci'][0])}, {pct(r['coverage_ci'][1])}] | "
                 f"{r['answered']}/{r['n']} | {pct(r['selective_accuracy'])} "
                 f"[{pct(r['selective_accuracy_ci'][0])}, {pct(r['selective_accuracy_ci'][1])}] | "
                 f"{100 * (r['selective_accuracy'] - ab['systems_full_coverage']['S3']['accuracy']):+.1f} pp "
                 f"[{100 * r['diff_vs_reference_ci'][0]:+.1f}, {100 * r['diff_vs_reference_ci'][1]:+.1f}] | "
                 f"{pct(r['S1_on_answered'])} / {pct(r['S2_on_answered'])} | {pct(r['S3_on_abstained'])} | "
                 f"{r['verification_tokens_per_q']:,.0f} |")
    L += ["", "Full-coverage systems on the same questions: " + "; ".join(
        f"{k} {pct(v['accuracy'])} [{pct(v['ci_lo'])}, {pct(v['ci_hi'])}]"
        for k, v in ab["systems_full_coverage"].items()), "",
        "AURC (lower is better): " + "; ".join(f"{k} {v['aurc']:.4f}" for k, v in ab["curves"].items())
        + f"; random abstention {ab['aurc_random']:.4f}; oracle {ab['aurc_oracle']:.4f}.",
        "AURC gain over random abstention [95% bootstrap CI]: " + "; ".join(
            f"{k} {v['gain_vs_random']['gain']:+.4f} [{v['gain_vs_random']['ci'][0]:+.4f}, "
            f"{v['gain_vs_random']['ci'][1]:+.4f}]" for k, v in ab["curves"].items()), "",
        f"Wrong S3 answers ({len(ab['wrong_answers'])}) and their signals:", ""]
    for k, s in ab["wrong_answers"].items():
        on = [n for n, v in s.items() if v is True]
        L.append(f"- {k}: " + (", ".join(on) if on else "no signal") + f"; doubt count {s['doubt_count']}")
    L += [""]
    for name, r in ab["policies"].items():
        if r["abstained_qids"]:
            L.append(f"- {name} abstains on: " + ", ".join(r["abstained_qids"]))
    L += ["", "## 2. Confidence-based escalation", "",
          f"Claims: {cc['claims']}; missing confidence: {cc['missing']}; distinct values: {cc['distinct_values']}.",
          f"Decision: {cc['decision']}.", "",
          "## 3. Verifier agreement (agent's original claim values)", "",
          f"{dg['claims']} claims in {dg['questions']} answered questions. 'Doubt' = flag or not-enough-information.", "",
          "| Pair | Claims | Agreement (doubt vs pass) | κ (doubt) | κ (flag) | Position counts |",
          "|---|---|---|---|---|---|"]
    for name, p in dg["pairs"].items():
        kd = "n/a" if p["kappa_doubt"] != p["kappa_doubt"] else f"{p['kappa_doubt']:.2f}"
        kf = "n/a" if p["kappa_flag"] != p["kappa_flag"] else f"{p['kappa_flag']:.2f}"
        L.append(f"| {name} | {p['claims']} | {pct(p['agree_doubt']) if p['claims'] else 'n/a'} | {kd} | {kf} | "
                 + ", ".join(f"{k} {v}" for k, v in sorted(p["table"].items())) + " |")
    L += ["", "### Who was right when two checks disagreed", "",
          "Judged at answer level: the flagging check's proposed value is applied alone and the "
          "answer re-scored against the audited gold.", ""]
    for name, t in dg["who_was_right"].items():
        if t:
            L.append(f"- {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(t.items())))
    L += ["", "### Effect of each check's proposed corrections (applied alone)", ""]
    for c, t in dg["per_check_effect"].items():
        L.append(f"- {c}: " + (", ".join(f"{k} {v}" for k, v in sorted(t.items())) or "none"))
    L += ["", "### Priority rule (V3 > V1 > V2) on claims with two or more proposals", ""]
    if not dg["priority_conflicts"]:
        L.append("No claim received proposals from two checks.")
    for c in dg["priority_conflicts"]:
        L.append(f"- {c['qid']} {c['claim']}: chosen {c['chosen']}; proposals "
                 + ", ".join(f"{k}={v:g} ({c['effects'][k]})" for k, v in c["proposals"].items())
                 + ("; proposals agree" if c["agree"] else "; proposals conflict"))
    L += ["", "### Cascade arbitration (first-stage doubt, V3 decides)", "",
          "- Tally: " + ", ".join(f"{k} {v}" for k, v in sorted(dg["cascade_arbitration_tally"].items()))]
    for a in dg["cascade_arbitration"]:
        L.append(f"  - {a['qid']} {a['claim']}: doubted by {'+'.join(a['doubted_by'])}; V3 {a['V3']}; {a['verdict']}")
    L += ["", "### Question-level changes versus S2", ""]
    for name, f in dg["flips_vs_S2"].items():
        L.append(f"- {name}: helped {f['helped']}, harmed {f['harmed']}" + (": " + "; ".join(
            f"{r['qid']} ({'fixed' if r['after'] else 'broken'} by {'+'.join(r['by']) or '—'})"
            for r in f["cases"]) if f["cases"] else ""))
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def figure(ab, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    styles = {"doubt count over all cached checks": ("#C26A2E", "s", 7, 1),
              "cascade signals (no extra cost)": ("#3B6EA5", "o", 5, 2)}
    for name in styles:
        cv = ab["curves"][name]
        col, mk, ms, z = styles[name]
        xs = [p["coverage"] * 100 for p in cv["points"]]
        ys = [p["selective_accuracy"] * 100 for p in cv["points"]]
        ax.plot(xs, ys, "-", marker=mk, ms=ms, color=col, zorder=z,
                label=f"{name} (AURC {cv['aurc']:.3f})")
    s = ab["systems_full_coverage"]
    ax.plot([100], [s["S1"]["accuracy"] * 100], "v", color="black", ms=7, mfc="white", zorder=3)
    ax.annotate("S1", (100, s["S1"]["accuracy"] * 100), xytext=(-16, -3), textcoords="offset points", fontsize=8)
    ax.plot([100], [s["S3"]["accuracy"] * 100], "D", color="black", ms=7, mfc="white", zorder=3)
    ax.annotate("S2 = S3 = P0", (100, s["S3"]["accuracy"] * 100), xytext=(-62, -12), textcoords="offset points",
                fontsize=8)
    seen = {}
    for name, r in ab["policies"].items():
        if name.startswith("P0"):
            continue
        key = (round(r["coverage"], 6), round(r["selective_accuracy"], 6))
        seen.setdefault(key, []).append(name.split()[0])
    for (cov, acc), names in seen.items():
        ax.plot([cov * 100], [acc * 100], "x", color="black", ms=8, zorder=4)
        ax.annotate(" = ".join(names), (cov * 100, acc * 100), xytext=(-4, 7), textcoords="offset points",
                    fontsize=8, ha="right")
    ax.set_xlabel("Coverage (% of questions answered)")
    ax.set_ylabel("Selective accuracy (%)")
    ax.set_xlim(58, 102)
    ax.set_ylim(70, 100)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(d, f"fig_risk_coverage.{ext}"), dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--config", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    st = load_state(cfg, a.split)
    d = os.path.join(cfg["out_dir"], "analysis", a.split)
    os.makedirs(d, exist_ok=True)
    ab, cc, dg = abstention(st), confidence_check(st), disagreement(st)
    for name, obj in (("abstention.json", ab), ("confidence_check.json", cc), ("disagreement.json", dg)):
        with open(os.path.join(d, name), "w") as f:
            json.dump(obj, f, indent=1, default=float)
    write_markdown(ab, cc, dg, os.path.join(d, "analysis.md"))
    figure(ab, d)
    print("wrote", sorted(os.listdir(d)))


if __name__ == "__main__":
    main()
