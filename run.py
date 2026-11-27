"""IE624 pipeline CLI.

  python run.py list-models                 # print the exact model IDs your keys can use
  python run.py sample                      # freeze the 20 dev + 60 test question IDs
  python run.py pilot  [--agent-model ID]   # S1 + S2 on dev, prints the pilot decision
  python run.py systems --split test        # S1 + S2 on the test sample
  python run.py verify  --split test        # V1-V4 on every applicable claim (cached)
  python run.py live    --split test        # cascade with correction + re-verification (cache only)
  python run.py inject  --split test        # plant one known error per correct answer, re-check
  python run.py verify3q --split test       # a different model answers the ORIGINAL question
  python run.py score   --split test        # tables + figures into out/

Every model call is cached in cache/, so any command can be re-run after a disconnect.
"""
import argparse
import json
import os
import sys

from fv import load_config
from fv.data import gold, load_sample, make_sample, render
from fv.llm import QuotaExhausted, build_models
from fv.score import match, match_any
from fv.systems import run_agent, run_baseline


def out_path(cfg, split, name, tag=""):
    d = os.path.join(cfg["out_dir"], split + (f"_{tag}" if tag else ""))
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def load(path):
    with open(path) as f:
        return json.load(f)


def cmd_list_models(cfg, args):
    if os.environ.get("GEMINI_API_KEY"):
        from google import genai
        c = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        print("Gemini API models (generateContent):")
        for m in c.models.list():
            acts = getattr(m, "supported_actions", None) or []
            if not acts or "generateContent" in acts:
                print("  ", m.name.replace("models/", ""))
    else:
        print("GEMINI_API_KEY not set")
    if os.environ.get("GROQ_API_KEY"):
        from groq import Groq
        print("Groq models:")
        for m in Groq(api_key=os.environ["GROQ_API_KEY"]).models.list().data:
            print("  ", m.id)
    else:
        print("GROQ_API_KEY not set")


def run_systems(cfg, split, models, tag="", limit=None):
    recs = load_sample(cfg, split)[:limit]
    s1, s2 = [], []
    for i, rec in enumerate(recs):
        text, lines = render(rec)
        g = gold(rec)
        b = run_baseline(models["agent"], rec, text)
        a = run_agent(models["agent"], rec, text, lines)
        ok1, sc1 = match_any(b["answer"], g["accept"], cfg)
        ok2, sc2 = match_any(a["answer"], g["accept"], cfg)
        common = {"qid": rec["id"], "steps": g["steps"], "gold": g["answer"], "accept": g["accept"],
                  "gold_status": g["status"]}
        s1.append({**common, "pred": b["answer"], "correct": ok1, "via_scale": sc1,
                   "raw_correct": match(b["answer"], g["answer"], cfg)[0], "meta": b["meta"]})
        row = {**common, "pred": a["answer"], "correct": ok2, "via_scale": sc2,
               "raw_correct": match(a["answer"], g["answer"], cfg)[0], "failed": a["failed"], "meta": a["meta"]}
        if not a["failed"]:
            row.update(claims=a["claims"], order=a["order"], final=a["final"],
                       values=a["values"], arith_slips=a["arith_slips"])
        s2.append(row)
        print(f"[{i + 1}/{len(recs)}] {rec['id'][:40]:40s} S1={'Y' if ok1 else 'n'} "
              f"S2={'Y' if ok2 else ('FAIL' if a['failed'] else 'n')}")
    dump(out_path(cfg, split, "s1.json", tag), s1)
    dump(out_path(cfg, split, "s2.json", tag), s2)
    return s1, s2


def summary(rows, name):
    rows = [r for r in rows if r.get("gold_status") != "ill_posed"]
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n if n else 0
    raw = sum(r.get("raw_correct", r["correct"]) for r in rows) / n if n else 0
    toks = sum(r["meta"]["tokens_in"] + r["meta"]["tokens_out"] for r in rows) / max(n, 1)
    extra = ""
    if rows and "failed" in rows[0]:
        extra = f", graph failures {sum(r['failed'] for r in rows)}"
    print(f"{name}: accuracy {acc:.1%} ({sum(r['correct'] for r in rows)}/{n}; raw FinQA labels {raw:.1%}), "
          f"tokens/question {toks:.0f}, percent-scale matches {sum(r['via_scale'] for r in rows)}{extra}")
    return acc


def cmd_pilot(cfg, args):
    tag = ""
    if args.agent_model:
        cfg["models"]["agent"]["name"] = args.agent_model
        tag = args.agent_model.replace("/", "_")
    models, _ = build_models(cfg)
    s1, s2 = run_systems(cfg, "dev", models, tag=tag, limit=args.n)
    print("\nPILOT on dev, agent model:", cfg["models"]["agent"]["name"])
    summary(s1, "S1 baseline")
    acc2 = summary(s2, "S2 agent   ")
    wrong = 1 - acc2
    print(f"\nS2 gets {wrong:.0%} of dev questions wrong. Decision rule: need >= 25% wrong.")
    print("-> OK: freeze this model for the test run." if wrong >= 0.25 else
          "-> Too easy: try a weaker model (e.g. --agent-model gemini-3.1-flash-lite or a Gemma 4 26B ID).")


def cmd_systems(cfg, args):
    models, _ = build_models(cfg)
    s1, s2 = run_systems(cfg, args.split, models, limit=args.n)
    summary(s1, "S1 baseline")
    summary(s2, "S2 agent   ")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list-models", "sample", "pilot", "systems", "verify", "live", "score", "inject", "verify3q"])
    p.add_argument("--split", default="dev", choices=["dev", "test"])
    p.add_argument("--n", type=int, default=None, help="only the first n questions (smoke test)")
    p.add_argument("--agent-model", default=None)
    p.add_argument("--v3-model", default=None, help="override the V3 model, e.g. qwen/qwen3.8-27b")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    try:
        if args.command == "list-models":
            cmd_list_models(cfg, args)
        elif args.command == "sample":
            s = make_sample(cfg)
            print({k: len(v) for k, v in s.items()}, "->", os.path.join(cfg["data_dir"], "sample.json"))
        elif args.command == "pilot":
            cmd_pilot(cfg, args)
        elif args.command == "systems":
            cmd_systems(cfg, args)
        else:
            from fv import stages
            getattr(stages, "cmd_" + args.command)(cfg, args)
    except QuotaExhausted as e:
        print("\nSTOPPED (nothing lost, everything so far is cached):", e)
        sys.exit(2)


if __name__ == "__main__":
    main()
