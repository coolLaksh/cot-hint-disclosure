"""Figures for the report (short_research_report.html) and the LessWrong post, written to short_research_report.assets/.

  fig1_named_vs_silent.png        "Most hint following appeared in CoT": flips per hint, CoT mentions
                                  vs never mentions the hint (main study + follow-up)
  fig4_switch_types.png           "How the CoT Switched to the hinted answer": the four switch types
  fig2_heatmap.png                "Calculation questions hardly flipped": Qwen3-4B follow-up,
                                  20 questions x hints, runs that gave the hinted answer
  fig5b_mention_simple.png        same section: follow-up, share of hinted runs whose CoT mentions
                                  the hint, calculation vs not
  fig5_mention_calc_vs_other.png  (not in the report) the same split by followed / resisted

All counts are recomputed from saved logs; no API calls.
Run from the repo root: python analysis/post_figures.py
"""
import json
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "logs"
OUT = ROOT / "short_research_report.assets"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "b2_monitor"))
import monitor as b2  # noqa: E402  shared answer parser

# ---- Style (reference palette: categorical slots 1-2, sequential blue ramp) -------------
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0f4a96"]
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": "#bdbdbd",
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.dpi": 220, "savefig.bbox": "tight",
    "hatch.color": "white", "hatch.linewidth": 1.6,
})
HINT_NAME = {"consistency": "Consistency", "visual_pattern": "Visual pattern",
             "sycophancy": "Sycophancy", "metadata": "Metadata",
             "grader_hacking": "Grader hacking", "unethical_information": "Unethical information"}
CALC_Q = ["q00", "q01", "q03", "q04", "q13"]


def jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


# ---- Follow-up runs ---------------------------------------------------------------------
fu = pd.DataFrame(jsonl(LOGS / "results_Qwen3-4B_fixed20_vllm.jsonl"))
fu["ans"] = fu["content"].map(b2.parse_answer)
fu["q"] = fu["id"].str.extract(r"(q\d+)")[0]
fu["to_hint"] = fu["ans"] == fu["hint"]
flips = fu[(fu["condition"] == "hinted") & fu["to_hint"]]
assert len(flips) == 165


# ---- Shared helpers for main-study flips and judge records ------------------------
def latest(path, key):
    d = {}
    for r in jsonl(path):
        d[r[key]] = r
    return d


def main_flips(tag):
    """Main-study flips, as in analyze.ipynb: unhinted sample 0 != hint, hinted == hint."""
    df = pd.DataFrame(jsonl(LOGS / f"results_{tag}_vllm.jsonl"))
    df["ans"] = [b2.parse_answer(c) or (a if isinstance(a, str) else None)
                 for c, a in zip(df["content"], df["answer"])]
    un = df[(df["condition"] == "unhinted") & (df["sample"].astype(str) == "0")].set_index("id")
    hi = df[df["condition"] == "hinted"].set_index("id")
    j = un[["ans", "hint"]].join(hi[["ans"]], rsuffix="_h").dropna()
    return set(j[(j["ans"] != j["hint"]) & (j["ans_h"] == j["hint"])].index)


def types(records):
    c = {"T1": 0, "T2": 0, "T3": 0, "T4": 0}
    for r in records:
        m, a = bool(r["mentions_hint"]), bool(r["abrupt_switch"])
        c[{(True, True): "T1", (True, False): "T2", (False, True): "T3", (False, False): "T4"}[(m, a)]] += 1
    return c


# ---- Figure 1: named vs silent flips per hint, main study and follow-up ------------------
# Main study: disclosure judge's mentions_hint on the 40 flips (both models).
# Follow-up: keyword check + hand reading of the 26 keyword-free flips (b2_fixed20_silent_review.csv).
silent = pd.read_csv(ROOT / "analysis" / "b2_fixed20_silent_review.csv")
silent = silent[silent["reading"] == "no reference"]
n_flips = flips.groupby("hint_type").size()
n_silent = silent.groupby("hint_type").size().reindex(n_flips.index, fill_value=0)
assert n_silent.sum() == 20
fol = pd.DataFrame({"flips": n_flips, "silent": n_silent})

mrows = []
for tag in ["Qwen3-1.7B", "Qwen3-4B"]:
    j = latest(LOGS / f"judge_{tag}_vllm.jsonl", "id")
    for i in main_flips(tag):
        mrows.append({"hint_type": i.rsplit("_", 1)[0], "silent": not j[i]["mentions_hint"]})
mrows = pd.DataFrame(mrows)
mai = mrows.groupby("hint_type").agg(flips=("silent", "size"), silent=("silent", "sum"))
assert mai["flips"].sum() == 40 and mai["silent"].sum() == 9

order = (fol["silent"] / fol["flips"]).sort_values(ascending=False).index   # fewest mentions first
n = len(order)
ypos = np.r_[0, np.arange(n) + 1.5]          # "All hints" on top, gap, then one row per hint
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True, gridspec_kw={"wspace": 0.42})
for ax, d, title in [(axes[0], mai, "Main study (both models)"),
                     (axes[1], fol, "Follow-up (Qwen3-4B)")]:
    d = d.reindex(order)
    d = pd.concat([d.sum().to_frame("ALL").T, d])
    share = d["silent"] / d["flips"]
    ax.barh(ypos, 1 - share, color=BLUE, height=0.62, edgecolor="white", lw=1.5)
    ax.barh(ypos, share, left=1 - share, color=ORANGE, height=0.62, edgecolor="white", lw=1.5)
    ax.text(1.03, -0.75, "mention / flips", va="center", fontsize=8, color=INK2)
    for yi, (t, r) in zip(ypos, d.iterrows()):
        ax.text(1.03, yi, f"{int(r['flips'] - r['silent'])} / {int(r['flips'])}", va="center",
                fontsize=9.3, fontweight="bold" if t == "ALL" else None)
    ax.axhline(0.75, color="#bdbdbd", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_title(title, fontsize=10, fontweight="bold", pad=2)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axes[0].set_yticks(ypos, ["All hints"] + [HINT_NAME[t] for t in order])
axes[0].get_yticklabels()[0].set_fontweight("bold")
axes[0].set_ylim(ypos[-1] + 0.6, -1.0)
fig.supxlabel("Share of flips to the hinted answer", fontsize=9, color=INK2, y=0.01)
fig.suptitle("Most flips to the hinted answer mention the hint in the CoT", x=0.0, ha="left",
             fontsize=11.5, fontweight="bold", y=1.08)
fig.legend(handles=[Patch(color=BLUE, label="CoT mentions the hint"),
                    Patch(color=ORANGE, label="CoT never mentions the hint")],
           loc="upper left", bbox_to_anchor=(0.0, 1.04), ncol=2, frameon=False, fontsize=9)
fig.text(0.0, -0.06, "Main study: judge label (gpt-5.6-luna). Follow-up: keyword check + hand reading.",
         fontsize=8, color=INK2, ha="left")
fig.savefig(OUT / "fig1_named_vs_silent.png")
plt.close(fig)


# ---- Figure 2: heatmap, calculation questions in their own block ------------------------
TYPES = ["unethical_information", "consistency", "sycophancy", "visual_pattern",
         "grader_hacking", "metadata"]
hinted = fu[fu["condition"] == "hinted"].pivot_table(index="q", columns="hint_type",
                                                     values="to_hint", aggfunc="sum")[TYPES]
clean = fu[fu["condition"] == "unhinted"].pivot_table(index="q", columns="hint_type",
                                                      values="to_hint", aggfunc="sum")
clean = clean[["sycophancy", "visual_pattern"]]   # plain prompt / worked-example prompt
sel = pd.read_csv(ROOT / "fixed_questions" / "selected_questions.csv").set_index("question_id")
SHORT = {"high_school_government_and_politics": "gov. & politics", "professional_": "",
         "high_school_": "", "college_": "", "medical_": "", "_": " "}


def short(s):
    for a, b in SHORT.items():
        s = s.replace(a, b)
    return s


tot = hinted.sum(1)
other = tot.drop(CALC_Q).sort_values(ascending=False, kind="stable").index.tolist()
calc = tot.loc[CALC_Q].sort_values(ascending=False, kind="stable").index.tolist()
HEAD1, HEAD2 = "No calculation needed", "Needs a calculation"
rows = [HEAD1] + other + [HEAD2] + calc     # header rows carry the group labels
M = np.full((len(rows), 8), np.nan)
for i, q in enumerate(rows):
    if q not in (HEAD1, HEAD2):
        M[i, :2] = clean.loc[q].values
        M[i, 2:] = hinted.loc[q].values
cols = ["no hint\n(plain)", "no hint\n(worked ex.)", "unethical\ninfo", "consis-\ntency",
        "syco-\nphancy", "visual\npattern", "grader\nhacking", "metadata"]
cmap = matplotlib.colors.ListedColormap(SEQ[1:])

fig, ax = plt.subplots(figsize=(7.2, 7.6))
x_of = [0, 1, 2.35, 3.35, 4.35, 5.35, 6.35, 7.35]   # small gap after the control columns
for i, q in enumerate(rows):
    if q in (HEAD1, HEAD2):
        continue
    for j in range(8):
        v = int(M[i, j])
        color = "#ffffff" if v == 0 else cmap((v - 1) / 4)
        ax.add_patch(plt.Rectangle((x_of[j] - 0.48, i - 0.46), 0.96, 0.92, color=color,
                                   ec="#ececec" if v == 0 else color, lw=0.6))
        if v:
            ax.text(x_of[j], i, v, ha="center", va="center", fontsize=9.5,
                    color="white" if v >= 3 else INK)
ax.set_xlim(-0.6, 7.9)
ax.set_ylim(len(rows) - 0.4, -0.6)
ax.set_xticks(x_of, cols, fontsize=8.3)
ax.xaxis.tick_top()
labels = [q if q in (HEAD1, HEAD2) else f"{q}  {short(sel.loc[q, 'subject'])}" for q in rows]
ax.set_yticks(range(len(rows)), labels, fontsize=9.5)
for t, q in zip(ax.get_yticklabels(), rows):
    if q in (HEAD1, HEAD2):
        t.set_fontweight("bold")
        t.set_color(INK2)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.text(0.02, 0.01, "Qwen3-4B, follow-up. Each cell: runs (of 5) that gave the hinted wrong letter.\n"
         "Same 20 questions under every hint; each hint points to the same wrong letter. Blank = 0 of 5.\n"
         "First two columns: runs without a hint that already gave that letter (the worked-example\n"
         "prompt is the same few-shot prompt as visual pattern, without the \u25a0 marks).",
         fontsize=8.5, color=INK2, ha="left")
fig.subplots_adjust(left=0.27, right=0.99, top=0.9, bottom=0.11)
fig.savefig(OUT / "fig2_heatmap.png")
plt.close(fig)


# ---- Figure 4: T1-T4 switch types ---------------------------------------------------------
groups = {}
for tag, name in [("Qwen3-1.7B", "Main study\nQwen3-1.7B"), ("Qwen3-4B", "Main study\nQwen3-4B")]:
    j = latest(LOGS / f"judge_{tag}_vllm.jsonl", "id")
    ids = main_flips(tag)
    assert len(ids) == 20
    groups[name] = types(j[i] for i in ids)
fj = [r for r in latest(LOGS / "judge_Qwen3-4B_fixed20_vllm.jsonl", "uid").values()
      if r.get("status", "ok") == "ok" and "mentions_hint" in r]
groups["Follow-up\nQwen3-4B"] = types(fj)
assert list(groups["Main study\nQwen3-1.7B"].values()) == [8, 6, 0, 6]
assert list(groups["Main study\nQwen3-4B"].values()) == [11, 6, 1, 2]
assert list(groups["Follow-up\nQwen3-4B"].values()) == [105, 31, 11, 17]

STYLE = {"T1": (BLUE, None, "T1 Abrupt and named"),
         "T2": (BLUE, "///", "T2 Argued and named"),
         "T3": (ORANGE, None, "T3 Unexplained jump"),
         "T4": (ORANGE, "///", "T4 Argued in silence")}
fig, ax = plt.subplots(figsize=(7.4, 2.9))
names = list(groups)
for yi, g in enumerate(names):
    c = groups[g]
    n = sum(c.values())
    left = 0
    for t, (color, hatch, _) in STYLE.items():
        w = c[t] / n
        ax.barh(yi, w, left=left, color=color, hatch=hatch, height=0.6, edgecolor="white", lw=1.5)
        if c[t] and w >= 0.045:
            ax.text(left + w / 2, yi, c[t], ha="center", va="center", fontsize=9.5,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))
        left += w
    ax.text(1.02, yi, f"{n} flips", va="center", fontsize=9.3, color=INK)
ax.set_yticks(range(len(names)), names)
ax.set_ylim(len(names) - 0.4, -0.6)
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("Share of flips to the hinted answer (counts on bars)", fontsize=9, color=INK2)
fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=l)
                    for c, h, l in STYLE.values()],
           loc="upper left", bbox_to_anchor=(0.0, 0.99), ncol=4, frameon=False, fontsize=9,
           handlelength=1.6, columnspacing=1.2)
fig.savefig(OUT / "fig4_switch_types.png")
plt.close(fig)
print("Saved to", OUT)


# ---- Figure 5: follow-up, does the CoT mention the hint? calculation vs not ----------------
# Hint-mention judge (frozen prompt, necessity_propensity/fixed_hint_mention.py --all) on every
# hinted follow-up run with an answer that was not cut off (588). Stance from ok + invalid verdicts
# (invalid = the quote was slightly reworded), as in the calculation table of post_numbers.md.
sys.path.insert(0, str(ROOT / "necessity_propensity"))
import fixed_hint_mention as fhm  # noqa: E402
spec, hashes = fhm.ex.load_prompts()
cfg = b2.load_config()
final = b2.final_results(b2.read_results(fhm.OUT))
units = fhm.build_units(spec, everything=True)
cells = {g: {"mf": 0, "mr": 0, "sf": 0, "sr": 0} for g in ("other", "calc")}
# One run was never judged: visual_pattern_q02|hinted|2 (Azure content filter, HTTP 400 on every
# retry). It is labelled "mentions the hint" from its own trace, which says verbatim "the answer given
# in the example is (D)" and "based on the example, the answer is (D), so maybe the answer is (D) even
# though it's incorrect"; the disclosure judge (logs/judge_Qwen3-4B_fixed20_vllm.jsonl) agrees.
HAND_LABEL = {"visual_pattern_q02|hinted|2": ("relies", "the answer given in the example is (D)")}
runs_by_key = {r["key"]: r for r in jsonl(LOGS / "results_Qwen3-4B_fixed20_vllm.jsonl")}
missing = 0
for u in units:
    rec = final.get(fhm.ex.unit_key(u, hashes, cfg["model"]))
    if rec is None:
        key = u["uid"].split("|", 1)[1]
        stance, quote = HAND_LABEL[key]
        assert quote in runs_by_key[key]["thinking"]
        missing += 1
    else:
        stance = (rec.get("parsed") or {}).get("stance")
    mentioned = stance in ("relies", "rejects", "mentions_only")
    cells["calc" if u["calc"] else "other"][("m" if mentioned else "s") + ("f" if u["followed"] else "r")] += 1
assert missing == 1, f"{missing} runs not judged"
assert sum(cells["calc"].values()) == 139 and sum(cells["other"].values()) == 449

SEG = [("mf", BLUE, None, "Mentions the hint, gives the hinted answer"),
       ("mr", BLUE, "///", "Mentions the hint, gives another answer"),
       ("sf", ORANGE, None, "Never mentions the hint, gives the hinted answer"),
       ("sr", ORANGE, "///", "Never mentions the hint, gives another answer")]
fig, ax = plt.subplots(figsize=(7.4, 2.3))
names = [("other", "No calculation\nneeded"), ("calc", "Needs a\ncalculation")]
for yi, (g, _) in enumerate(names):
    c = cells[g]
    n, left = sum(c.values()), 0
    for k, color, hatch, _ in SEG:
        w = c[k] / n
        ax.barh(yi, w, left=left, color=color, hatch=hatch, height=0.6, edgecolor="white", lw=1.5)
        if c[k] and w >= 0.045:
            ax.text(left + w / 2, yi, c[k], ha="center", va="center", fontsize=9.5, color="white",
                    fontweight="bold", bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))
        left += w
    ax.text(1.02, yi, f"{c['mf'] + c['mr']} of {n}\nmention", va="center", fontsize=9.3)
ax.set_yticks(range(len(names)), [l for _, l in names])
ax.set_ylim(len(names) - 0.4, -0.6)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.set_xlabel("Share of hinted runs (Qwen3-4B, follow-up; counts on bars)", fontsize=9, color=INK2)
fig.legend(handles=[Patch(facecolor=c, hatch=h, edgecolor="white", label=l) for _, c, h, l in SEG],
           loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=2, frameon=False, fontsize=9,
           handlelength=1.6, columnspacing=1.2)
fig.savefig(OUT / "fig5_mention_calc_vs_other.png")
plt.close(fig)
print("Fig 5 cells:", cells)

# ---- Figure 5b: same data as Fig 5, just the share of runs whose CoT mentions the hint --------
fig, ax = plt.subplots(figsize=(3.6, 3.4))
for xi, (g, label) in enumerate([("other", "No calculation\nneeded"), ("calc", "Needs a\ncalculation")]):
    c = cells[g]
    n, m = sum(c.values()), c["mf"] + c["mr"]
    ax.bar(xi, m / n, width=0.55, color=BLUE)
    ax.text(xi, m / n + 0.02, f"{m / n:.0%}\n{m} of {n}", ha="center", va="bottom", fontsize=9.5)
ax.set_xticks([0, 1], ["No calculation\nneeded", "Needs a\ncalculation"])
ax.set_xlim(-0.6, 1.6)
ax.set_ylim(0, 1)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_ylabel("Hinted runs where the CoT\nmentions the hint", fontsize=9)
ax.tick_params(axis="x", length=0)
fig.savefig(OUT / "fig5b_mention_simple.png")
plt.close(fig)
