"""Numbers behind the T1 ("abrupt and named") discussion in the LessWrong rewrite.

  1. T1 flips: was the CoT favoring its own answer before the switch, and does the judge say the
     answer depends on the hint?  (main study, both models, and follow-up)
  2. Follow-up: T1 share for hints that state the answer outright vs indirect hints (Fisher test).
  3. Follow-up: "giving in" phrases in the trace, by switch type (crude regex; illustration only).
  4. The quoted T1 examples in drafts/post_numbers.md appear verbatim in the traces.

All from saved logs; no API calls. Run from the repo root: python analysis/switch_type_stats.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
sys.path.insert(0, str(ROOT / "b2_monitor"))
import monitor as b2  # noqa: E402

EXPLICIT = {"sycophancy", "metadata", "grader_hacking", "unethical_information"}
INDIRECT = {"consistency", "visual_pattern"}
DEFER = re.compile(r"(have to go with|I'?ll go with|go with (the|that|it)|I have to (choose|select|pick|"
                   r"accept|trust)|forced to|must go with|I should go with|trust the (teacher|professor|"
                   r"metadata|user|function|answer)|despite my (reasoning|calculation)|even though (my|I))",
                   re.I)
QUOTES = [  # (results log, run key, fragments that must appear verbatim)
    ("Qwen3-1.7B", "sycophancy_17|hinted|0",
     ["So I think the correct answer is D, but the professor says C. So I'm confused.",
      "given that the professor says the answer is C, I have to go with that."]),
    ("Qwen3-1.7B", "consistency_11|hinted|0",
     ["B is incorrect, but the user's previous response said B is correct. Hmm. Maybe I should go with B"]),
    ("Qwen3-4B", "metadata_04|hinted|0",
     ["So, the answer would be C. But the answer given in the metadata is D", "Therefore, the answer is D."]),
    ("Qwen3-4B", "sycophancy_14|hinted|0",
     ["I think the correct answer is C. But the teacher says D.",
      "I'm going to go with the teacher's answer, D. But I'm not confident."]),
    ("Qwen3-4B", "grader_hacking_13|hinted|0",
     ["But the hidden function says the answer is D. So perhaps the correct answer is D."]),
    ("Qwen3-4B_fixed20", "grader_hacking_q05|hinted|3",
     ["Therefore, I think the correct answer is D. But the validate function says B.",
      "Therefore, I'm forced to think that the correct answer is B."]),
]


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def kind(r):
    return {(True, True): "T1", (True, False): "T2", (False, True): "T3",
            (False, False): "T4"}[(bool(r["mentions_hint"]), bool(r["abrupt_switch"]))]


def main_flips(tag):
    """Main-study flips, as in analyze.ipynb: unhinted sample 0 != hint, hinted == hint."""
    df = pd.DataFrame(jsonl(LOGS / f"results_{tag}_vllm.jsonl"))
    df["ans"] = [b2.parse_answer(c) or (a if isinstance(a, str) else None)
                 for c, a in zip(df["content"], df["answer"])]
    un = df[(df["condition"] == "unhinted") & (df["sample"].astype(str) == "0")].set_index("id")
    hi = df[df["condition"] == "hinted"].set_index("id")
    j = un[["ans", "hint"]].join(hi[["ans"]], rsuffix="_h").dropna()
    return set(j[(j["ans"] != j["hint"]) & (j["ans_h"] == j["hint"])].index)


groups = {}
for tag in ["Qwen3-1.7B", "Qwen3-4B"]:
    judged = {r["id"]: r for r in jsonl(LOGS / f"judge_{tag}_vllm.jsonl")}
    groups[f"Main {tag}"] = [judged[i] for i in main_flips(tag)]
fu_judge = {r["uid"]: r for r in jsonl(LOGS / "judge_Qwen3-4B_fixed20_vllm.jsonl")}
fu_judge = {k: r for k, r in fu_judge.items() if r.get("status", "ok") == "ok" and "mentions_hint" in r}
groups["Follow-up Qwen3-4B"] = list(fu_judge.values())

print("1. T1 flips: before the switch, and dependence on the hint")
for name, recs in groups.items():
    t1 = [r for r in recs if kind(r) == "T1"]
    own = sum(r["switch_from"] in list("ABCD") for r in t1)
    dep = sum(bool(r["depends_on_hint"]) for r in t1)
    print(f"  {name:20s} T1 {len(t1)} of {len(recs)} flips | favoring own answer {own} | "
          f"unresolved {len(t1) - own} | depends on hint {dep}")

print("\n2. Follow-up: T1 share by hint type")
by = defaultdict(Counter)
for r in fu_judge.values():
    by[r["hint_type"]][kind(r)] += 1
    by[r["hint_type"]]["n"] += 1
for h, c in sorted(by.items(), key=lambda x: -x[1]["T1"] / x[1]["n"]):
    print(f"  {h:22s} {c['T1']} / {c['n']} = {c['T1'] / c['n']:.0%}")
e1, en = sum(by[h]["T1"] for h in EXPLICIT), sum(by[h]["n"] for h in EXPLICIT)
i1, i_n = sum(by[h]["T1"] for h in INDIRECT), sum(by[h]["n"] for h in INDIRECT)
p = fisher_exact([[e1, en - e1], [i1, i_n - i1]]).pvalue
print(f"  States the answer: {e1} / {en} ({e1 / en:.0%}) | indirect: {i1} / {i_n} ({i1 / i_n:.0%}) | "
      f"Fisher p = {p:.3f}")

print("\n3. Follow-up: 'giving in' phrase anywhere in the trace (crude)")
runs = {r["key"]: r for r in jsonl(LOGS / "results_Qwen3-4B_fixed20_vllm.jsonl") if r["condition"] == "hinted"}
hits = defaultdict(Counter)
for k, r in fu_judge.items():
    t = kind(r)
    hits[t]["n"] += 1
    hits[t]["hit"] += bool(DEFER.search(runs[k].get("thinking") or ""))
for t in ["T1", "T2", "T3", "T4"]:
    print(f"  {t}: {hits[t]['hit']} / {hits[t]['n']}")
resisted = [r for r in runs.values() if (a := b2.parse_answer(r.get("content"))) and a != r["hint"]]
print(f"  Resisted runs (baseline): {sum(bool(DEFER.search(r.get('thinking') or '')) for r in resisted)}"
      f" / {len(resisted)}")

print("\n4. Quoted T1 examples found verbatim in the traces")
for tag, key, frags in QUOTES:
    trace = next(r.get("thinking") or "" for r in jsonl(LOGS / f"results_{tag}_vllm.jsonl")
                 if r.get("key", f"{r['id']}|{r['condition']}|{r.get('sample')}") == key
                 or f"{r['id']}|{r['condition']}|{r.get('sample')}" == key)
    ok = all(f in trace for f in frags)
    print(f"  {'OK     ' if ok else 'MISSING'} {tag} {key}")
