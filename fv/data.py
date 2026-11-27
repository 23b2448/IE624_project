"""FinQA loading, stratified sampling and report rendering."""
import json
import os
import random
import urllib.request

FINQA_URL = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{split}.json"


def load_split(cfg, split):
    path = os.path.join(cfg["data_dir"], f"{split}.json")
    if not os.path.exists(path):
        print(f"downloading FinQA {split} ...")
        urllib.request.urlretrieve(FINQA_URL.format(split=split), path)
    with open(path) as f:
        return json.load(f)


def n_steps(rec):
    return len([s for s in rec["qa"]["program"].split("),") if s.strip()])


def ops(rec):
    return [s.split("(")[0].strip() for s in rec["qa"]["program"].split("),")]


def make_sample(cfg):
    """Frozen sample: dev questions from FinQA dev, test questions from FinQA test."""
    rng = random.Random(cfg["seed"])
    out = {}
    for split in ("dev", "test"):
        recs = load_split(cfg, split)
        ok = [r for r in recs
              if not set(ops(r)) & set(cfg["sample"]["exclude_ops"])
              and isinstance(r["qa"]["exe_ans"], (int, float))]
        three = sorted([r["id"] for r in ok if n_steps(r) >= 3])
        two = sorted([r["id"] for r in ok if n_steps(r) == 2])
        spec = cfg["sample"][split]
        ids = rng.sample(three, spec["n_3plus"]) + rng.sample(two, spec["n_2"])
        out[split] = ids
    path = os.path.join(cfg["data_dir"], "sample.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def load_sample(cfg, split):
    path = os.path.join(cfg["data_dir"], "sample.json")
    if not os.path.exists(path):
        make_sample(cfg)
    with open(path) as f:
        ids = json.load(f)[split]
    by_id = {r["id"]: r for r in load_split(cfg, split)}
    return [by_id[i] for i in ids]


def render(rec):
    """Report as numbered lines. Text lines t1.., table rows r1.. (header is r0).

    Returns (text_for_prompt, {line_id: line_text}).
    """
    lines = {}
    k = 0
    for s in rec["pre_text"]:
        s = s.strip()
        if s and s != ".":
            k += 1
            lines[f"t{k}"] = s
    for i, row in enumerate(rec["table"]):
        lines[f"r{i}"] = " | ".join(c.strip() for c in row)
    for s in rec["post_text"]:
        s = s.strip()
        if s and s != ".":
            k += 1
            lines[f"t{k}"] = s
    text = "\n".join(f"[{lid}] {t}" for lid, t in lines.items())
    return text, lines


_AUDIT = None


def audit():
    """Gold-label audit of the sampled questions (data/gold_audit.json)."""
    global _AUDIT
    if _AUDIT is None:
        from . import ROOT
        path = os.path.join(ROOT, "data", "gold_audit.json")
        _AUDIT = json.load(open(path)) if os.path.exists(path) else {}
    return _AUDIT


def gold(rec):
    """Gold for one question. answer = raw FinQA exe_ans; accept = audited acceptable answers;
    status = ok | fixed | ambiguous | ill_posed (ill-posed questions are excluded from accuracy)."""
    qa = rec["qa"]
    a = audit().get(rec["id"], {})
    raw = float(qa["exe_ans"])
    return {"answer": raw, "accept": a.get("accept") or [raw], "status": a.get("status", "ok"),
            "audit_note": a.get("note", ""), "program": qa["program"],
            "gold_inds": qa.get("gold_inds", {}), "steps": n_steps(rec)}
