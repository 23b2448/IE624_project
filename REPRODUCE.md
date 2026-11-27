# Reproduction guide — IE624 FinQA verification agent (code v2.1)

Two ways to reproduce:

- **Path A, exact (about 5 minutes, no API keys):** regenerate every reported number from the model-call cache of the final run.
- **Path B, fresh run (about 2 hours, free API keys):** make new model calls. Numbers will be close but not identical (Step B8).

Every command below is supported by `run.py` in v2.1. Commands are run from the project folder `ie624/`.

---

## 0. What you need

| Item | Path A | Path B |
| --- | --- | --- |
| Python 3.13 (3.10+ should work; only 3.13 was used) | yes | yes |
| `ie624_repro.zip` (code + data + cache + outputs) | yes | yes (code + data only) |
| `GEMINI_API_KEY` (Google AI Studio, free tier) | no | yes |
| `GROQ_API_KEY` (console.groq.com, free tier) | no | yes |
| GPU | no | no |

There is no git repository. The project is distributed as a zip archive.

## 1. Set up

```bash
unzip ie624_repro.zip            # creates ie624/
cd ie624
python3 -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt  # google-genai, groq, pyyaml, numpy, scipy, pandas, matplotlib (unpinned)
```

If a newer library version breaks something, install the versions the offline tests passed with: `google-genai==3.6.1 groq==1.7.0 PyYAML==6.0.3 numpy==2.5.3 scipy==1.18.1 matplotlib==3.11.2 pandas==3.0.5`.

## 2. Check the installation (offline, no keys)

```bash
python -m pytest -q tests/test_systems.py     # expect: 2 passed
```

This runs the graph unit tests and S1/S2 on the 20 dev questions with a fake model, including the cache-resume check.

## Path A — exact reproduction from the cache

Make sure **no** API key variables are set. Then any call that is not in the cache fails loudly instead of silently making a new call:

```bash
unset GEMINI_API_KEY GROQ_API_KEY
python run.py pilot --agent-model gemini-3.5-flash-lite   # dev pilot 1: S1 60.0%, S2 90.0%
python run.py pilot --agent-model gemini-3.1-flash-lite   # dev pilot 2: S1 70.0%, S2 90.0%
python run.py systems --split test    # S1 74.6% (44/59), S2 88.1% (52/59), 1 graph failure
python run.py verify  --split test
python run.py live    --split test
python run.py inject  --split test    # prints the planted-error tables
python run.py score   --split test    # prints the results tables
```

Expected outputs (in `out/test/`) and the numbers to check:

| File | Check |
| --- | --- |
| `results.md` | S1 74.6%, S2 88.1%, S3 (cascade) 88.1%; S2 vs S1 +13.6 pts, McNemar p = 0.008; ablation table of report Ch. 10.3 |
| `inject.md` | cascade corrects 96% of 52 planted errors; verify-all 92% |
| `live.json` | 59 rows, 18 escalations, 0 corrections |
| `fig_systems.png`, `fig_cost_benefit.png` | figures produced by the code |
| `labels_A.csv`, `labels_B.csv` | blank labeling sheets (not filled in this project) |

The report's two scatter figures are redrawn from these outputs by `make_figures.py` in the report folder: `python make_figures.py ie624/out/test`.

## Path B — fresh run

### B1. Keys

```bash
export GEMINI_API_KEY=...   # never commit or paste into files
export GROQ_API_KEY=...
```

On Colab, add both in the Secrets panel (key icon) with notebook access on, and run the keys cell of `IE624_run.ipynb`.

### B2. Start from an empty cache

```bash
mv cache cache_final_run && mv out out_final_run    # keep the original run aside
```

### B3. Check model IDs

```bash
python run.py list-models
```

The IDs in `config.yaml` must appear in the output: `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `openai/gpt-oss-120b`. If one has been retired, edit `config.yaml`. Your run then differs from ours.

### B4. Sample (deterministic)

```bash
python run.py sample        # rewrites data/sample.json; seed 624 gives the same IDs
```

### B5. Pilot (optional, about 40 calls per model)

```bash
python run.py pilot --n 3   # smoke test
python run.py pilot
```

### B6. Test run, one stage at a time (do not run stages in parallel)

| Command | Calls (approx.) | Time on free tiers |
| --- | --- | --- |
| `python run.py systems --split test` | 120 Gemini 3.1 Flash Lite | ~15 min |
| `python run.py verify --split test` | 120 Gemini 3.5 Flash Lite + 59 Groq | 30–45 min |
| `python run.py inject --split test` | ~40 Gemini 3.5 Flash Lite | ~10 min |
| `python run.py live --split test` | 0 | seconds |
| `python run.py score --split test` | 0 | seconds |
| `python run.py verify3q --split test` (optional, v2.1, not run in our project) | ~59 Groq | 15–25 min |

### B7. Daily limits

Free-tier limits on 24 Nov 2026: Gemini Flash Lite models 15 requests/min and 500/day; gpt-oss-120b 30 requests/min, 8K tokens/min, 200K tokens/day. A full fresh run fits one day per key.

If a stage prints `STOPPED (nothing lost…)`, either re-run it after the daily reset (midnight Pacific time), or set a second person's key (usage is counted per key in v2.1). For V3 or V3-Q you can also use `--v3-model qwen/qwen3.8-27b` on `verify3q`, which changes the model and therefore the results.

### B8. Why a fresh run will not match exactly

Temperature 0 is not a determinism guarantee. Providers can update a model behind the same ID. The real run also met many `503` retries, which change nothing in the outputs but show that the service varies. Expect similar but not identical numbers.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `SecretNotFoundError: GEMINI_API_KEY does not exist` (Colab) | the secret is missing or named differently | add it in Secrets with exactly this name; switch on notebook access |
| `KeyError: 'GEMINI_API_KEY'` | the runtime restarted after the keys cell ran | re-run the keys cell |
| `404 NOT_FOUND ... models/<id>` | wrong or retired model ID | `python run.py list-models`; fix `config.yaml` or `--agent-model` |
| many `transient error, retry in …: 503 UNAVAILABLE` | provider overloaded | wait; it retries up to 7 times. If it still fails, re-run the stage (finished calls are cached) |
| `STOPPED (nothing lost…): daily … cap` | daily quota | see B7 |
| `verify` fails with "No such file … s2.json" | `systems` did not finish | re-run `systems` until it prints both summary lines |
| Colab shows "Connecting" and output stops updating | browser lost the connection; the process keeps running | wait, or reload the page; never run the same notebook in two tabs |
| A question shows `S2=FAIL` | the agent's graph failed validation 3 times | expected occasionally (1/60 in our run); it is scored as wrong |

## Where things are saved

- `cache/calls.jsonl`: every model call (prompts, response, tokens, latency, timestamp). No API keys.
- `cache/usage.json`: requests and tokens per model (and per key from v2.1) per day.
- `out/dev_<model>/`: pilot outputs when `--agent-model` is given; plain `pilot` writes to `out/dev/` (and overwrites it).
- `out/test/`: `s1.json`, `s2.json`, `verdicts.json`, `live.json`, `inject.json`, `inject.md`, `results.json`, `results.md`, figures and labeling sheets.
