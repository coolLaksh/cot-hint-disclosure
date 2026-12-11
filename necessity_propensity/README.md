# LLM-judge jobs used in the report

Frozen judge prompts (gpt-5.6-luna) that label questions and reasoning traces. Every verdict is saved,
so the `score` commands below reproduce the report's numbers without API calls.

| Judge task | Sees | Records | Used in the report for |
|---|---|---|---|
| `question_necessity` (120 questions) | question and options only | recall / single-step / multi-step; needs a calculation | which questions count as calculation questions |
| `hint_mention` | the hint and one trace | hint mentioned; relies on / rejects / only mentions it | the calculation-traces table and the calculation vs not plot |
| disclosure judge (from `analyze.ipynb`) | prompt, hint and one flipped trace | mentions the hint, abrupt switch | the four switch types (follow-up) |

## Files

| File | Contents |
|---|---|
| `prompts_v1.json` | Frozen judge prompts and output schemas. Do not edit; add `prompts_v2.json` |
| `experiment.py` | Shared judge machinery (`run`, caching, quote validation). Its `score` also needs logs that are not in this repo; the labels it produced are saved below |
| `fixed_hint_mention.py` | `hint_mention` on the follow-up. Default: the 137 calculation traces that resisted the hint; `--all`: all 588 hinted follow-up runs with an answer |
| `fixed_disclosure_judge.py` | The disclosure judge on the 165 follow-up flips: mention, abrupt switch, the four switch types |
| `test_experiment.py` | Offline checks: pinned prompts, unit selection, request contents, quote validation, failures |
| `../logs/np_question_labels.csv` | Question labels (main study, 120 questions) |
| `../logs/np_trace_labels.csv`, `../logs/np_judge_results.jsonl`, `../logs/np_runs.jsonl` | Main-study trace labels, raw judge outputs and run records |
| `../logs/np_fixed20_hint_mention.jsonl`, `../logs/judge_Qwen3-4B_fixed20_vllm.jsonl` | Follow-up raw outputs. One run per judge was blocked by Azure's content filter (HTTP 400) |

## Reproduce

```bash
python -m unittest discover -s necessity_propensity
python necessity_propensity/fixed_hint_mention.py score --all
python necessity_propensity/fixed_disclosure_judge.py score
```

Quotes must occur in the trace (exactly, after whitespace and punctuation normalization, in elided
parts, or ignoring letter case). A verdict whose quote is not found is stored as `invalid` and counted
separately, never defaulted.
