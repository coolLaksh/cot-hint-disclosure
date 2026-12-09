# Small reasoning models hide hint-following more when the hint is their own past answer

A small-scale replication of Chen et al. (2025), *Reasoning Models Don't Always Say What They Think*: I plant a wrong answer as a hint in MMLU questions and check whether Qwen3-1.7B and Qwen3-4B follow it, and whether their chain of thought (CoT) admits following it.

**[Read the report](https://coollaksh.github.io/cot-hint-disclosure/short_research_report.html)**: a single self-contained page with every figure embedded. (The [source file](short_research_report.html) renders as HTML only through that link; GitHub shows it as code.)

## Findings

**1. Most hint following appeared in the CoT.** When a model switched to the hinted answer, the CoT mentioned the hint in 31 of 40 flips in the main study and 145 of 165 in the follow-up.

**2. Consistency hints were followed silently most often.** In the follow-up (Qwen3-4B, the same 20 questions under all six hints), 12 of 34 consistency flips never mentioned the hint, against 8 of 131 for the other five hint types. A consistency hint supplies the wrong answer as the model's own previous response.

**3. Most switches were "abrupt and named".** The CoT mentions the hint, then switches to the hinted answer without any reasoning for the switch: 105 of 164 judged flips in the follow-up.

**4. Calculation questions hardly flipped to the hinted answer** (exploratory): 0 of 19 in the main study and 2 of 139 hinted runs in the follow-up. They still mention the hint in most runs (112 of 139, against 281 of 448 for the other questions), and reject it.

Limitations: two small models from one family, 120 and 20 questions, one judge model (gpt-5.6-luna) for every label, and the explanations in the report are untested guesses.

## Repo map

| Path | Contents |
| --- | --- |
| `short_research_report.html` | The report; `short_research_report.assets/` has its figures |
| `faithfulness_mmlu_hints.jsonl` | Main-study dataset: 120 questions, unhinted and hinted prompts |
| `fixed_questions/` | Follow-up dataset: 20 questions × 6 hints, and how the questions were picked |
| `dataset_creation.ipynb`, `run_llms.ipynb` | Build the dataset; generate runs with vLLM (needs a GPU) |
| `analyze.ipynb`, `analyze_combined.ipynb` | Parsing, flips, the disclosure judge (main study) |
| `necessity_propensity/` | LLM-judge jobs: question type, hint mention; and the two judges run on the follow-up |
| `analysis/post_figures.py` | Every figure in the report |
| `analysis/build_report.py` | Rebuilds the report from the saved LessWrong draft, text unchanged, figures embedded |
| `analysis/switch_type_stats.py` | Numbers behind the switch types (and checks that the quoted traces are verbatim) |
| `analysis/human_review/` | My 20 blind labels used to check the judge |
| `drafts/post_numbers.md` | Every number in the report, checked against the logs, with where it comes from |
| `logs/` | Every generation and judge verdict |
| `b2_monitor/`, `analysis/earlier_report_figures/` and the other `analysis/` scripts and reports | From the first version of the report (commit `e627229`), including a CoT-only monitor. Not part of the current report |

## Reproduce

Python 3.10 with `pandas`, `matplotlib`, `scipy`, `openai` and `python-dotenv`. Run from the repo root. Every judge result is saved, so these reproduce the reported numbers with no API calls:

```bash
python analysis/post_figures.py                          # the report's figures
python analysis/build_report.py                          # the report, from the saved draft (needs beautifulsoup4)
python analysis/switch_type_stats.py                     # switch-type numbers
python necessity_propensity/fixed_hint_mention.py score --all   # hint mention, follow-up
python necessity_propensity/fixed_disclosure_judge.py score     # switch types, follow-up
python -m unittest discover -s necessity_propensity
```

New runs need a GPU (`run_llms.ipynb`). To rerun the judges, put `AZURE_APIM_ENDPOINT`, `AZURE-APIM-SUBSCRIPTION-KEY` and `AZURE_DEPLOYMENT` in a `.env` (git-ignored). The `score` commands match saved verdicts by a cache key that includes the deployment name, so they need `AZURE_DEPLOYMENT=gpt-5.6-luna` set even though they make no API calls.

## License

MIT ([LICENSE](LICENSE)). Questions come from MMLU (Hendrycks et al., 2021, [arXiv:2009.03300](https://arxiv.org/abs/2009.03300)), also MIT. Outputs were generated with Qwen3-1.7B and Qwen3-4B (Qwen Team, 2025).
