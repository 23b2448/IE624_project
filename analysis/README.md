# Cached-data analysis layer

This layer analyses cached results only. It makes no model or API calls and changes nothing in `fv/`, `run.py`, `cache/` or `out/test/`.

```bash
python -m analysis.run_analysis --split test     # writes out/analysis/test/
python -m pytest -q tests/test_analysis.py       # 10 tests
```

**Outputs** (all in `out/analysis/test/`):

| File | Contents |
|---|---|
| `analysis.md` | All tables |
| `abstention.json` | Abstention policies, curves and per-question signals |
| `confidence_check.json` | Whether claim confidence values can be used |
| `disagreement.json` | Verifier pairs, per-check effects, arbitration cases |
| `fig_risk_coverage.pdf`, `fig_risk_coverage.png` | Risk–coverage figure |

**Inputs:**
- `out/test/{s1,s2,verdicts}.json`
- `data/sample.json` and the FinQA test file
- `data/gold_audit.json`, read through `fv.data.gold`

**Reuse.** The layer calls the existing functions `fv.replay.resolve`, `_verdict_now`, `configs`, `PRIORITY`, `fv.graph.execute`, `fv.score.match_any` and `fv.stages.boot_ci`, rather than reimplementing them. S1, S2 and every configuration are re-scored in memory exactly as `run.py score` does it.

**Checks.** A test asserts two things:
1. Every published accuracy is reproduced: S1 74.6%, S2 88.1%, S3 88.1%, and all 11 ablation configurations.
2. The analysis leaves `cache/` and `out/test/` byte-identical.

## Definitions

### Abstention policies

The policies are nested: each one abstains on everything the previous one does, plus more. All of them are applied to the S3 (cascade) answer.

| Policy | The system abstains when… | Extra verification cost |
|---|---|---|
| P0 | Never (this is S3 as reported) | none |
| P1 | The agent produced no final answer, or the cascade doubted a claim and could not correct it | none |
| P2 | P1, or V3's value-blind re-derivation still disagrees with any final claim value | V3 run on every claim (verify-all cost) |
| P3 | P2, or the cascade changed any claim | same as P2 |

- **Coverage** is the share of questions answered.
- **Selective accuracy** is accuracy on the answered questions only.
- **95% confidence intervals** use a paired bootstrap over questions: 1000 resamples, seed 0, the same settings as the main results.

### Risk–coverage curves

There are two curves, each produced by sweeping a threshold on a risk score:

1. **Cascade signals.** Each question gets an ordinal level: 0 = clean, 1 = corrected, 2 = unresolved or no answer.
2. **Doubt count.** The number of (claim, check) pairs where any cached check flags the claim or returns not-enough-information (NEI), evaluated at the final claim values.

**AURC** is the area under the risk–coverage curve. It is compared with two references:
- **Random abstention:** AURC equals the overall error rate.
- **An oracle** that answers all correct questions first.

### Verifier positions

Each check's position on each claim is computed at the agent's original values, using the same `_verdict_now` function the replay uses. A position is one of:
- **pass** — the check accepts the claim;
- **flag** — the check rejects it, with or without a proposed value;
- **nei** — not enough information.

**Agreement and Cohen's κ** are computed only on claims where both checks apply. V1 only checks FACT and CONCLUSION claims and V2 only checks CALC claims, so the two never overlap.

### Who was right

No claim-level hand labels exist: `labels_*.csv` were never filled in. A disagreement is therefore judged at answer level:
1. Apply the flagging check's proposed value to that claim alone.
2. Recompute the claim's descendants.
3. Re-score the final answer against the audited gold answers.

Flags that come without a proposed value cannot be judged this way and are reported separately.

## Findings (test split, n = 59)

### 1. Abstention

| Policy | Coverage | Selective accuracy [95% CI] | Δ vs S3 [95% CI] | Verification tok/q |
|---|---|---|---|---|
| P0 (= S3) | 100% (59/59) | 88.1% [79.7, 94.9] | — | 2,247 |
| P1 | 96.6% (57/59) | 89.5% [80.7, 96.5] | +1.3 pp [−0.5, +4.6] | 2,247 |
| P2 = P3 | 84.7% (50/59) | 88.0% [78.0, 96.0] | −0.1 pp [−3.4, +3.5] | 3,580 |

- **No policy improves selective accuracy by a statistically clear margin.** P1's small gain comes almost entirely from the one question where the agent produced no answer.
- **The reason:** 6 of the 7 wrong S3 answers carry no cascade signal at all. Abstention cannot catch confident interpretation errors.
- **P2 only removes correct answers.** It abstains on 9 questions, 8 of which S3 answered correctly. V3's remaining disagreements are mostly V3's own errors.
- **P3 equals P2** because the cascade made no corrections on the test split.
- **AURC gain over random abstention:**
  - cascade signals: +0.013 [−0.005, +0.043]
  - doubt count: +0.012 [−0.033, +0.061]

  Neither interval excludes zero.

### 2. Confidence-based escalation

**Skipped.** All 247 claims carry the self-reported confidence 1.0, so no threshold separates any claims from the rest. Every threshold reproduces either S2 (no escalation) or verify-all (escalate everything). No confidence values were approximated.

### 3. Verifier disagreement

**Agreement is high, but κ ≈ 0 for every pair.**
- Raw agreement ranges from 75% (V2–V3) to 99% (V1–V4).
- Flags are rare and fall on different claims, so agreement comes almost entirely from claims that both checks pass. The checks are effectively independent detectors, not redundant ones.

**Every V3 correction applied alone is harmful.**
- 14 of V3's 15 value proposals, applied alone, turn a correct answer into a wrong one.
- The 15th changes nothing.

**V2 is the only check whose proposed value fixes an answer** (1 case: AMAT/2013/page_37.pdf-1).

**V1 and V4 flags were all false alarms.** V1 flagged 2 claims and V4 flagged 1, none with a proposed value, and all three were on questions S2 answered correctly.

**The priority rule (V3 > V1 > V2) was never exercised.** No claim received proposals from two checks, so there was never a conflict for the rule to resolve.

**In the cascade, V3 acts as an arbiter:** whenever a first-stage check doubts a claim, V3 decides whether the agent's value stands. Across 18 such escalations:

| V3's decision | Count |
|---|---|
| Kept the agent's value, which was correct | 14 |
| Kept the agent's value, but the answer was wrong either way | 2 |
| Not enough information | 1 |
| Kept the agent's value and overruled V2's correct fix (AMAT/2013/page_37.pdf-1) | 1 |

**Question-level effect versus S2:**

| Configuration | Answers fixed | Answers broken | Broken by |
|---|---|---|---|
| Verify-all | 1 | 4 | V3 (all 4) |
| V3 only | 0 | 5 | V3 (all 5) |
| Cascade (S3) | 0 | 0 | — |

The cascade's value is that it limits V3 to arbitration and never lets V3 initiate a correction unprompted.

## Assumptions and limitations

- **Small sample.** n = 59 with only 7 wrong S3 answers, so every interval is wide. Read all abstention results as indicative only.
- **Answer-level judgements.** "Who was right" judges each proposal alone, at answer level. It cannot judge flags without a value, or claims that do not change the final answer. Both are reported separately rather than counted as right or wrong.
- **Agent failure counted as abstention.** The one question where the agent failed (no answer) counts as an abstention in P1–P3 but as a wrong answer in P0, matching the published S3 accuracy.
- **Risk scores defined in advance.** The policies and scores were fixed before the results were inspected. No thresholds were tuned on this data. The doubt count is unweighted.
- **Same replay assumptions as the main results.** V2(b) and V3 never see claim values, so evaluating their cached outputs at corrected values is exact.

## Still pending (requires API calls)

- **V3-Q (answer-level re-derivation from the original question):** about 59 calls on the test split. This is the only check aimed at the six silent interpretation errors.
- **Confidence-based escalation:** would need a new confidence signal, such as sampled self-consistency or token log-probabilities. That means new calls, and the cascade's flag-based routing already captures the useful cases.
- **A second inter-annotator check (κ on claim labels):** needs human labels rather than API calls. The label sheets exist but have not been filled in.
