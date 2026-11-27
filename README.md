# IE624: Evidence-Grounded Financial QA with Independent Verification (project code)

This folder is the complete code for the project: the pipeline, the cached-data analysis layer, the tests, the Colab notebook, and the scripts that generate the report's figures and tables. It also contains the cache of every model call from the final run, so all reported numbers can be regenerated without API keys.

## Contents

```
run.py                  command-line entry point: sample, pilot, systems, verify, live, score, inject, verify3q, list-models
config.yaml             models, tolerances, sample sizes and paths
requirements.txt        Python dependencies
IE624_run.ipynb         Colab notebook used for the real runs
fv/                     the pipeline
  data.py                 FinQA loading, rendering and the gold-label audit
  llm.py                  Gemini/Groq client with on-disk cache and retries
  graph.py                claim-graph validation, topological order, restricted evaluator
  systems.py              S1 (direct answer) and S2 (tool-using agent)
  verify.py               V1 evidence, V2 calculation, V3 re-derivation, V4 domain rules, V3-Q
  replay.py               correction and the cascade, replayed from cached verdicts
  inject.py               planted-error experiment
  score.py                answer matching and tolerances
  stages.py               run stages, bootstrap, McNemar, kappa, result tables
analysis/               cached-data analysis layer (no model calls)
  core.py                 selective prediction, risk-coverage, bootstrap, agreement
  run_analysis.py         abstention, confidence check, verifier disagreement
  README.md               definitions (see the note below)
tests/                  pytest suite (12 tests)
data/                   frozen sample, gold-label audit, FinQA files
cache/                  calls.jsonl (all 446 model calls), usage.json
out/                    results: test/, dev/, dev_gemini-3.5-flash-lite/, analysis/test/
report_scripts/         figure and table generators used for the Markdown and LaTeX reports
REPRODUCE.md            full reproduction guide (exact replay and fresh run)
```

## Quick start (exact reproduction, no API keys)

```bash
pip install -r requirements.txt
python -m pytest -q                              # 12 tests
python run.py score --split test                 # S1/S2/S3 and ablation tables from the cache
python run.py inject --split test                # planted-error experiment from the cache
python -m analysis.run_analysis --split test     # abstention, confidence check, disagreement
```

A fresh run needs `GEMINI_API_KEY` and `GROQ_API_KEY` set as environment variables or Colab secrets; see `REPRODUCE.md`. No keys are included anywhere in this folder.

## Notes

- `python run.py verify3q --split test` (V3-Q) is implemented but has never been run on real data; it needs about 59 API calls.
- **Analysis prose superseded:** some prose in `analysis/README.md` and `out/analysis/test/analysis.md` was superseded by a later audit. Wherever the two disagree, the handover document (`IE624_Handover_Post_Report.md`) is correct. The numbers in these files are unaffected.
- **Config comment:** the comment in `config.yaml` saying that Gemma 4 31B was overloaded on 26 November is inaccurate. That model was never tested.
