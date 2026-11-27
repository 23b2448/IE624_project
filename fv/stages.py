"""Stages: verify (V1-V4 on every claim, cached), live (end-to-end cascade), score."""
import csv
import json
import math
import os
import random

import numpy as np

from .data import gold, load_sample, render
from .llm import build_models
from .replay import CHECKS, configs, original_flags, resolve
from .score import gold_numbers, match, match_any, program_values
from .verify import _close_scaled, run_v1, run_v2, run_v3, run_v4


def _dir(cfg, split):
    d = os.path.join(cfg["out_dir"], split)
    os.makedirs(d, exist_ok=True)
    return d


def _load(path):
    with open(path) as f:
        return json.load(f)


def _dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


# ------------------------------------------------------------------ verify
def cmd_verify(cfg, args, models=None):
    d = _dir(cfg, args.split)
    s2 = _load(os.path.join(d, "s2.json"))
    recs = {r["id"]: r for r in load_sample(cfg, args.split)}
    if models is None:
        models, _ = build_models(cfg)
    out = {}
    rows = [q for q in s2 if not q["failed"]][: args.n]
    for i, q in enumerate(rows):
        rec = recs[q["qid"]]
        text, lines = render(rec)
        claims, order, values = q["claims"], q["order"], q["values"]
        v = {"V1": run_v1(models["small"], rec, text, lines, claims),
             "V2": run_v2(models["small"], rec, claims, order, values),
             "V4": run_v4(rec, text, claims, order, values)}
        v["V3"] = run_v3(models["rederive"], rec, text, claims, values)
        out[q["qid"]] = v
        nflag = {k: sum(x["flag"] for x in vv.values()) for k, vv in v.items()}
        print(f"[{i + 1}/{len(rows)}] {q['qid'][:40]:40s} flags {nflag}")
        _dump(os.path.join(d, "verdicts.json"), out)
    print("verdicts ->", os.path.join(d, "verdicts.json"))


# ------------------------------------------------------------------ live (end-to-end cascade)
def cmd_live(cfg, args):
    d = _dir(cfg, args.split)
    s2 = _load(os.path.join(d, "s2.json"))
    ver = _load(os.path.join(d, "verdicts.json"))
    rows = [q for q in s2 if q["qid"] in ver][: args.n]
    out = []
    for q in rows:
        r = resolve(q, ver[q["qid"]], CHECKS, cascade=True)
        ok, _ = match_any(r["answer"], q["accept"], cfg)
        out.append({"qid": q["qid"], "s2_correct": q["correct"], "s3_correct": ok, **r})
        tag = "fixed" if ok and not q["correct"] else "broke" if q["correct"] and not ok else ""
        print(f"{q['qid'][:40]:40s} S2={'Y' if q['correct'] else 'n'} S3={'Y' if ok else 'n'} "
              f"corrections={len(r['corrections'])} escalated={len(r['escalated'])} {tag}")
    _dump(os.path.join(d, "live.json"), out)


# ------------------------------------------------------------------ statistics
def boot_ci(x, n=1000, seed=0):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b, n=1000, seed=0):
    """Paired bootstrap CI of mean(b - a) + exact McNemar p on question-level correctness."""
    from scipy.stats import binomtest
    a, b = np.asarray(a, float), np.asarray(b, float)
    diff = boot_ci(b - a, n, seed)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"diff": diff, "b_only": n01, "a_only": n10, "mcnemar_p": float(p)}


def kappa(x, y):
    cats = sorted(set(x) | set(y))
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


# ------------------------------------------------------------------ pre-labels + labeling sheets
def prelabel(rec, claim, value):
    """Unvalidated label from the gold program: does the value appear among gold numbers?"""
    if value is None:
        return "n/a"
    nums = gold_numbers(rec)
    return "likely_correct" if any(_close_scaled(abs(value), abs(g), 1e-3)[0] for g in nums if g is not None) \
        else "check"


def label_sets(cfg, qids):
    rng = random.Random(cfg["seed"] + 1)
    pick = sorted(rng.sample(qids, min(20, len(qids))))
    return {"A": pick[:12], "B": pick[7:]}  # 20 questions, 5 shared (pick[7:12]) for kappa


def write_label_sheets(cfg, split, s2, recs, d):
    good = [q for q in s2 if not q["failed"]]
    sets = label_sets(cfg, [q["qid"] for q in good])
    byq = {q["qid"]: q for q in good}
    cols = ["labeler", "qid", "question", "claim_id", "type", "text", "value", "unit", "period",
            "source_ref", "source_line", "expr", "gold_program", "gold_answer", "prelabel",
            "label", "error_type", "citation_ok", "notes"]
    for who, ids in sets.items():
        path = os.path.join(d, f"labels_{who}.csv")
        if os.path.exists(path.replace(".csv", "_filled.csv")):
            continue
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for qid in ids:
                q, rec = byq[qid], recs[qid]
                _, lines = render(rec)
                for cid in q["order"]:
                    c = q["claims"][cid]
                    w.writerow([who, qid, rec["qa"]["question"], cid, c["type"], c.get("text"),
                                q["values"].get(cid), c.get("unit"), c.get("period"), c.get("source_ref"),
                                lines.get(c.get("source_ref") or "", ""), c.get("expr"), rec["qa"]["program"],
                                rec["qa"]["exe_ans"], prelabel(rec, c, q["values"].get(cid)), "", "", "", ""])
    return sets


def read_labels(d):
    out = {}
    for who in ("A", "B"):
        p = os.path.join(d, f"labels_{who}_filled.csv")
        if os.path.exists(p):
            with open(p) as f:
                for r in csv.DictReader(f):
                    if r.get("label"):
                        out.setdefault((r["qid"], r["claim_id"]), {})[who] = r
    return out


# ------------------------------------------------------------------ score
def cmd_score(cfg, args):
    d = _dir(cfg, args.split)
    s1 = _load(os.path.join(d, "s1.json"))
    s2 = _load(os.path.join(d, "s2.json"))
    ver = _load(os.path.join(d, "verdicts.json")) if os.path.exists(os.path.join(d, "verdicts.json")) else {}
    recs = {r["id"]: r for r in load_sample(cfg, args.split)}
    for rows in (s1, s2):  # re-score from predictions so a scoring fix never needs new model calls
        for q in rows:
            g = gold(recs[q["qid"]])
            q["accept"], q["gold_status"] = g["accept"], g["status"]
            q["correct"], q["via_scale"] = match_any(q["pred"], g["accept"], cfg)
            q["raw_correct"] = match(q["pred"], g["answer"], cfg)[0]
    excluded = [q["qid"] for q in s2 if q.get("gold_status") == "ill_posed"]
    qids = [q["qid"] for q in s2 if q["qid"] not in excluded]
    steps = {q["qid"]: q["steps"] for q in s2}
    c1 = {q["qid"]: int(q["correct"]) for q in s1}
    c2 = {q["qid"]: int(q["correct"]) for q in s2}
    agent_tok = {q["qid"]: q["meta"]["tokens_in"] + q["meta"]["tokens_out"] for q in s2}
    base_tok = {q["qid"]: q["meta"]["tokens_in"] + q["meta"]["tokens_out"] for q in s1}
    raw1 = {q["qid"]: int(q.get("raw_correct", q["correct"])) for q in s1}
    raw2 = {q["qid"]: int(q.get("raw_correct", q["correct"])) for q in s2}
    audit_n = {}
    for q in s2:
        audit_n[q.get("gold_status", "ok")] = audit_n.get(q.get("gold_status", "ok"), 0) + 1
    res = {"split": args.split, "n": len(qids), "excluded_ill_posed": excluded, "gold_audit": audit_n,
           "systems": {}, "configs": {}, "pairs": {}}
    lines_md = [f"# Results ({args.split}, n = {len(qids)})", "",
                f"Gold-label audit of the sampled questions: {audit_n}. Accuracy uses the audited labels; "
                f"ill-posed questions excluded: {len(excluded)}. Raw FinQA-label accuracy: "
                f"S1 {np.mean([raw1[k] for k in qids]):.1%}, S2 {np.mean([raw2[k] for k in qids]):.1%}.", ""]

    # per config outcomes
    outcomes = {}
    for name, (checks, casc) in configs().items():
        oc = {}
        for q in s2:
            if q["failed"] or q["qid"] not in ver:
                oc[q["qid"]] = {"correct": c2[q["qid"]], "tokens": 0.0, "corrections": [], "unresolved": []}
                continue
            r = resolve(q, ver[q["qid"]], checks, casc)
            ok, _ = match_any(r["answer"], q["accept"], cfg)
            oc[q["qid"]] = {"correct": int(ok), **r}
        outcomes[name] = oc

    def acc_row(name, corr, tok):
        m, lo, hi = boot_ci([corr[k] for k in qids])
        sub = {}
        for lab, sel in (("2-step", lambda s: s == 2), ("3+ step", lambda s: s >= 3)):
            ks = [k for k in qids if sel(steps[k])]
            sub[lab] = float(np.mean([corr[k] for k in ks])) if ks else float("nan")
        return {"accuracy": m, "ci": [lo, hi], "tokens_per_q": float(np.mean([tok[k] for k in qids])), **sub}

    res["systems"]["S1 baseline"] = acc_row("S1", c1, base_tok)
    res["systems"]["S2 tool-using agent"] = acc_row("S2", c2, agent_tok)
    casc = outcomes["cascade: V1/V2+V4, then V3"]
    c3 = {k: casc[k]["correct"] for k in qids}
    res["systems"]["S3 verified agent (cascade)"] = acc_row(
        "S3", c3, {k: agent_tok[k] + casc[k]["tokens"] for k in qids})
    res["pairs"]["S2 vs S1"] = paired([c1[k] for k in qids], [c2[k] for k in qids])
    res["pairs"]["S3 vs S2"] = paired([c2[k] for k in qids], [c3[k] for k in qids])

    lines_md += ["## Three systems", "", "| System | Accuracy | 95% CI | 2-step | 3+ step | Tokens/question |",
                 "| --- | --- | --- | --- | --- | --- |"]
    for k, v in res["systems"].items():
        lines_md.append(f"| {k} | {v['accuracy']:.1%} | {v['ci'][0]:.1%}–{v['ci'][1]:.1%} | {v['2-step']:.1%} | "
                        f"{v['3+ step']:.1%} | {v['tokens_per_q']:.0f} |")
    lines_md += ["", "| Comparison | Δ accuracy | 95% CI | only later right | only earlier right | McNemar p |",
                 "| --- | --- | --- | --- | --- | --- |"]
    for k, v in res["pairs"].items():
        lines_md.append(f"| {k} | {v['diff'][0]:+.1%} | {v['diff'][1]:+.1%}–{v['diff'][2]:+.1%} | {v['b_only']} | "
                        f"{v['a_only']} | {v['mcnemar_p']:.3f} |")

    # ablation grid
    full_tok = np.mean([outcomes["all four (verify-all)"][k]["tokens"] for k in qids]) or 1.0
    lines_md += ["", "## Check-by-check ablation (static replay on cached verdicts)", "",
                 "| Configuration | Accuracy | Δ vs S2 | Beneficial | Harmful | Verification tokens/q | % of verify-all | Δ acc per 1k tokens |",
                 "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    base = np.mean([c2[k] for k in qids])
    for name, oc in outcomes.items():
        a = np.mean([oc[k]["correct"] for k in qids])
        ben = sum(1 for k in qids if oc[k]["correct"] and not c2[k])
        harm = sum(1 for k in qids if c2[k] and not oc[k]["correct"])
        tok = float(np.mean([oc[k]["tokens"] for k in qids]))
        per1k = (a - base) / (tok / 1000) if tok > 0 else float("nan")
        res["configs"][name] = {"accuracy": float(a), "delta": float(a - base), "beneficial": ben,
                                "harmful": harm, "tokens_per_q": tok, "pct_verify_all": tok / full_tok,
                                "delta_per_1k_tokens": per1k,
                                "corrections": sum(len(oc[k].get("corrections", [])) for k in qids),
                                "unresolved": sum(len(oc[k].get("unresolved", [])) for k in qids)}
        lines_md.append(f"| {name} | {a:.1%} | {a - base:+.1%} | {ben} | {harm} | {tok:.0f} | "
                        f"{tok / full_tok:.0%} | {per1k:+.4f} |")

    # flag rates on original claims (all claims, unlabeled) + pre-label agreement
    flag_rows, pre = [], {}
    for q in s2:
        if q["failed"] or q["qid"] not in ver:
            continue
        fl = original_flags(q, ver[q["qid"]])
        for cid, f in fl.items():
            pl = prelabel(recs[q["qid"]], q["claims"][cid], q["values"].get(cid))
            pre[(q["qid"], cid)] = pl
            flag_rows.append((q["qid"], cid, q["claims"][cid]["type"], f, pl))
    lines_md += ["", "## Flag rates on all claims (unvalidated pre-labels from gold programs)", "",
                 "| Check | Claims checked | Flagged | Flag rate | Flagged among 'check' pre-labels | Flagged among 'likely correct' |",
                 "| --- | --- | --- | --- | --- | --- |"]
    for chk in CHECKS:
        rows = [(f[chk], pl) for _, _, _, f, pl in flag_rows if chk in f]
        if not rows:
            continue
        n_ = len(rows)
        nf = sum(r["flag"] for r, _ in rows)
        bad = [r for r, pl in rows if pl == "check"]
        good = [r for r, pl in rows if pl == "likely_correct"]
        lines_md.append(f"| {chk} | {n_} | {nf} | {nf / n_:.0%} | "
                        f"{(sum(r['flag'] for r in bad) / len(bad)) if bad else float('nan'):.0%} | "
                        f"{(sum(r['flag'] for r in good) / len(good)) if good else float('nan'):.0%} |")

    # hand labels -> claim-level metrics + kappa
    if s2 and any(not q["failed"] for q in s2):
        sets = write_label_sheets(cfg, args.split, s2, recs, d)
        res["label_sets"] = sets
    labs = read_labels(d)
    if labs:
        both = [(v["A"]["label"].strip(), v["B"]["label"].strip()) for v in labs.values() if "A" in v and "B" in v]
        if both:
            res["kappa"] = kappa([a for a, _ in both], [b for _, b in both])
        lab = {k: (v.get("A") or v.get("B")) for k, v in labs.items()}
        lines_md += ["", f"## Claim-level metrics (hand-labeled, {len({k[0] for k in lab})} questions, "
                         f"{len(lab)} claims; Cohen's kappa on overlap = {res.get('kappa', float('nan')):.2f})", "",
                     "| Check | Recall on incorrect claims | False-alarm rate on correct claims | Claims |",
                     "| --- | --- | --- | --- |"]
        byk = {(qid, cid): f for qid, cid, _, f, _ in flag_rows}
        for chk in CHECKS:
            inc = [byk[k][chk]["flag"] for k, r in lab.items() if k in byk and chk in byk[k] and r["label"].lower().startswith("inc")]
            cor = [byk[k][chk]["flag"] for k, r in lab.items() if k in byk and chk in byk[k] and r["label"].lower().startswith("cor")]
            if inc or cor:
                lines_md.append(f"| {chk} | {np.mean(inc) if inc else float('nan'):.0%} (n={len(inc)}) | "
                                f"{np.mean(cor) if cor else float('nan'):.0%} (n={len(cor)}) | {len(inc) + len(cor)} |")
        numeric = [r for r in lab.values() if r["type"] in ("FACT", "CALC")]
        if numeric:
            ner = np.mean([r["label"].lower().startswith("inc") for r in numeric])
            cit = [r["citation_ok"].lower().startswith("y") for r in lab.values() if r["type"] == "FACT" and r["citation_ok"]]
            lines_md += ["", f"Numerical error rate (S2 claims): {ner:.1%}; citation correctness (FACT): "
                             f"{(np.mean(cit) if cit else float('nan')):.1%}"]
            res["numerical_error_rate"] = float(ner)
            res["citation_correctness"] = float(np.mean(cit)) if cit else None

    md_q, res_q = v3q_report(cfg, s2, d)
    lines_md += md_q
    if res_q:
        res["v3q"] = res_q
    _dump(os.path.join(d, "results.json"), res)
    with open(os.path.join(d, "results.md"), "w") as f:
        f.write("\n".join(lines_md) + "\n")
    _figures(res, d)
    print("\n".join(lines_md))
    print("\n->", os.path.join(d, "results.md"))


def _figures(res, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res["systems"])
    acc = [res["systems"][k]["accuracy"] for k in names]
    lo = [res["systems"][k]["accuracy"] - res["systems"][k]["ci"][0] for k in names]
    hi = [res["systems"][k]["ci"][1] - res["systems"][k]["accuracy"] for k in names]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.bar(range(len(names)), [a * 100 for a in acc], yerr=[[x * 100 for x in lo], [x * 100 for x in hi]],
           color="#4C78A8", capsize=4)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" (cascade)", "\n(cascade)") for n in names], fontsize=8)
    ax.set_ylabel("Answer accuracy (%)")
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig_systems.png"), dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.2, 4))
    for name, v in res["configs"].items():
        if name.startswith("S2"):
            continue
        ax.scatter(v["tokens_per_q"], v["delta"] * 100, color="#E45756" if "cascade" in name else "#4C78A8")
        ax.annotate(name, (v["tokens_per_q"], v["delta"] * 100), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.axhline(0, color="#999", lw=0.8)
    ax.set_xlabel("Verification tokens per question")
    ax.set_ylabel("Δ accuracy vs S2 (percentage points)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(d, "fig_cost_benefit.png"), dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ injected errors (priority 5)
def cmd_inject(cfg, args, models=None):
    from .inject import TYPES, make_injected
    d = _dir(cfg, args.split)
    s2 = _load(os.path.join(d, "s2.json"))
    recs = {r["id"]: r for r in load_sample(cfg, args.split)}
    if models is None:
        models, _ = build_models(cfg)
    planted, skipped = make_injected(cfg, s2, recs)
    planted = planted[: args.n]
    rows = []
    for i, (q, info) in enumerate(planted):
        rec = recs[q["qid"]]
        text, lines = render(rec)
        claims, order, values = q["claims"], q["order"], q["values"]
        v = {"V1": run_v1(models["small"], rec, text, lines, claims),
             "V2": run_v2(models["small"], rec, claims, order, values),
             "V3": run_v3(models["rederive"], rec, text, claims, values),
             "V4": run_v4(rec, text, claims, order, values)}
        target = info["claim"]
        det = {k: bool(v[k].get(target, {}).get("flag")) for k in CHECKS if target in v[k]}
        applicable = {k: target in v[k] for k in CHECKS}
        outcomes = {}
        for name, (checks, casc) in configs().items():
            r = resolve(q, v, checks, casc)
            ok, _ = match_any(r["answer"], q["accept"], cfg)
            outcomes[name] = {"restored": bool(ok), "tokens": r["tokens"], "corrections": len(r["corrections"])}
        rows.append({**info, "detected": det, "applicable": applicable, "outcomes": outcomes})
        print(f"[{i + 1}/{len(planted)}] {q['qid'][:36]:36s} {info['type']:7s} {target:4s} detected by "
              f"{[k for k, x in det.items() if x] or '-'}  cascade restored: "
              f"{outcomes['cascade: V1/V2+V4, then V3']['restored']}")
        _dump(os.path.join(d, "inject.json"), {"rows": rows, "skipped": skipped})
    _inject_report(rows, skipped, d)


def _inject_report(rows, skipped, d):
    from .inject import TYPES
    md = [f"## Injected errors ({len(rows)} correct S2 answers, one planted error each; "
          f"{len(skipped)} questions had no error that changes the answer)", "",
          "Detection = the check flags the claim that was changed (only claims the check applies to).", "",
          "| Check | " + " | ".join(TYPES) + " | All |", "| --- |" + " --- |" * (len(TYPES) + 1)]
    for chk in CHECKS:
        cells = []
        for t in list(TYPES) + ["all"]:
            sel = [r for r in rows if (t == "all" or r["type"] == t) and r["applicable"].get(chk)]
            cells.append(f"{np.mean([r['detected'][chk] for r in sel]):.0%} ({len(sel)})" if sel else "n/a")
        md.append(f"| {chk} | " + " | ".join(cells) + " |")
    md += ["", "Correction = the final answer is correct again after the configuration's corrections.", "",
           "| Configuration | " + " | ".join(TYPES) + " | All | Verification tokens/q |",
           "| --- |" + " --- |" * (len(TYPES) + 2)]
    names = list(rows[0]["outcomes"]) if rows else []
    for name in names:
        cells = []
        for t in list(TYPES) + ["all"]:
            sel = [r for r in rows if t == "all" or r["type"] == t]
            cells.append(f"{np.mean([r['outcomes'][name]['restored'] for r in sel]):.0%} ({len(sel)})" if sel else "n/a")
        tok = np.mean([r["outcomes"][name]["tokens"] for r in rows])
        md.append(f"| {name} | " + " | ".join(cells) + f" | {tok:.0f} |")
    with open(os.path.join(d, "inject.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


# ------------------------------------------------------------------ V3-Q (answer-level, original question)
def cmd_verify3q(cfg, args, models=None):
    from .verify import run_v3q
    d = _dir(cfg, args.split)
    s2 = _load(os.path.join(d, "s2.json"))
    recs = {r["id"]: r for r in load_sample(cfg, args.split)}
    if args.v3_model:
        cfg["models"]["rederive"]["name"] = args.v3_model
    if models is None:
        models, _ = build_models(cfg)
    out = {}
    rows = [q for q in s2 if not q["failed"] and q.get("gold_status") != "ill_posed"][: args.n]
    for i, q in enumerate(rows):
        rec = recs[q["qid"]]
        text, _ = render(rec)
        out[q["qid"]] = run_v3q(models["rederive"], rec, text, q["final"], q["values"])
        v = out[q["qid"]][q["final"]]
        print(f"[{i + 1}/{len(rows)}] {q['qid'][:40]:40s} agent={'Y' if q['correct'] else 'n'} "
              f"V3-Q={v['value']} {'DISAGREES' if v['flag'] else ''}")
        _dump(os.path.join(d, "verdicts_v3q.json"), {"model": cfg["models"]["rederive"]["name"], "v": out})
    print("->", os.path.join(d, "verdicts_v3q.json"))


def v3q_report(cfg, s2, d):
    """Question-level confusion of V3-Q disagreement vs agent correctness, and the override outcome."""
    p = os.path.join(d, "verdicts_v3q.json")
    if not os.path.exists(p):
        return [], {}
    data = _load(p)
    rows = []
    for q in s2:
        v = data["v"].get(q["qid"], {}).get(q.get("final"))
        if v is None or q.get("gold_status") == "ill_posed":
            continue
        v3q_ok = match_any(v["value"], q["accept"], cfg)[0] if v["value"] is not None else False
        rows.append({"qid": q["qid"], "agent_ok": bool(q["correct"]), "flag": bool(v["flag"]),
                     "nei": bool(v["nei"]), "v3q_ok": v3q_ok, "tokens": v["tokens"]})
    wrong = [r for r in rows if not r["agent_ok"]]
    right = [r for r in rows if r["agent_ok"]]
    override = [(r["v3q_ok"] if r["flag"] else r["agent_ok"]) for r in rows]
    res = {"model": data.get("model"), "n": len(rows),
           "flag_on_wrong": sum(r["flag"] for r in wrong), "n_wrong": len(wrong),
           "v3q_right_on_wrong": sum(r["flag"] and r["v3q_ok"] for r in wrong),
           "flag_on_right": sum(r["flag"] for r in right), "n_right": len(right),
           "agent_acc": float(np.mean([r["agent_ok"] for r in rows])) if rows else float("nan"),
           "v3q_acc": float(np.mean([r["v3q_ok"] for r in rows])) if rows else float("nan"),
           "override_acc": float(np.mean(override)) if rows else float("nan"),
           "tokens_per_q": float(np.mean([r["tokens"] for r in rows])) if rows else 0.0}
    md = ["", f"## V3-Q: a different model answers the ORIGINAL question ({res['model']}, n = {res['n']})", "",
          "| Measure | Value |", "| --- | --- |",
          f"| Disagrees with the agent when the agent is wrong | {res['flag_on_wrong']}/{res['n_wrong']} |",
          f"| ...and V3-Q's own answer is right | {res['v3q_right_on_wrong']}/{res['n_wrong']} |",
          f"| Disagrees when the agent is right (false alarm) | {res['flag_on_right']}/{res['n_right']} |",
          f"| V3-Q accuracy on its own | {res['v3q_acc']:.1%} |",
          f"| Agent accuracy | {res['agent_acc']:.1%} |",
          f"| Accuracy if V3-Q overrides the agent whenever they disagree | {res['override_acc']:.1%} |",
          f"| Tokens per question | {res['tokens_per_q']:.0f} |"]
    return md, res
