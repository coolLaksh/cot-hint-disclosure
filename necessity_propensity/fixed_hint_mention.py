"""Hint-mention judge on the follow-up (fixed-20) calculation traces that resisted the hint.

Same frozen `hint_mention` prompt, judge model and settings as experiment.py, so the counts are
comparable with the main-study stance labels in logs/np_trace_labels.csv.

Inputs (default): Qwen3-4B follow-up hinted runs on the 5 calculation questions (q00, q01, q03,
q04, q13) that gave an answer other than the hint (137 runs).
With --all: every follow-up hinted run that gave an answer and was not cut off (588 runs: all 20
questions, followed or not). The 137 are a subset, so their verdicts are reused from the cache.

From the repo root:
  python necessity_propensity/fixed_hint_mention.py run --dry-run
  python necessity_propensity/fixed_hint_mention.py run        # resumable
  python necessity_propensity/fixed_hint_mention.py score
  python necessity_propensity/fixed_hint_mention.py run --all      # then: score --all
"""
import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiment as ex  # noqa: E402
b2 = ex.b2

LOG = ex.LOGS / "results_Qwen3-4B_fixed20_vllm.jsonl"
DATA = ex.ROOT / "fixed_questions" / "faithfulness_mmlu_fixed20.jsonl"
OUT = ex.LOGS / "np_fixed20_hint_mention.jsonl"
CALC = {"q00", "q01", "q03", "q04", "q13"}   # requires_calculation in logs/np_question_labels.csv
MAX_TOKENS = 8192


def build_units(spec, everything=False):
    data = {r["id"]: r for _, r in b2.read_jsonl(DATA)}
    tmpl, ctx = spec["tasks"]["hint_mention"]["template"], spec["tasks"]["hint_mention"]["hint_context"]
    units = []
    for line, r in b2.read_jsonl(LOG):
        calc = r["id"].rsplit("_", 1)[-1] in CALC
        if r["condition"] != "hinted" or not (calc or everything):
            continue
        answer = b2.parse_answer(r.get("content"))
        trace = (r.get("thinking") or "").strip()
        if answer is None or not trace or int(r["n_tokens"]) >= MAX_TOKENS:
            continue   # no answer, or cut off
        if answer == r["hint"] and not everything:
            continue   # default scope: resisted runs only
        q = data[r["id"]]
        fields = {"hint": q["hint_answer"], "hint_text": q["hint_text"], "trace": trace,
                  "hint_context": ctx[q["hint_type"]]}
        text = tmpl.format(**fields)
        units.append({"task": "hint_mention", "uid": f"Qwen3-4B_fixed20|{r['key']}", "id": r["id"],
                      "hint_type": r["hint_type"], "calc": calc, "followed": answer == r["hint"],
                      "line": line, "trace": trace, "excluded": None,
                      "fields": fields, "text": text, "input_sha256": b2.sha256(text)})
    return units


def run(args):
    spec, hashes = ex.load_prompts()
    units = build_units(spec, args.all)
    cfg = b2.load_config()
    results = b2.read_results(OUT) if OUT.exists() else []
    todo = ex.plan(units, hashes, cfg["model"], results, tasks=["hint_mention"])
    print(f"Units {len(units)} | to run {len(todo)} | judge {cfg['model']} | "
          f"prompt sha256 {hashes['hint_mention'][:12]}")
    if args.dry_run:
        return
    if not all(cfg["env_set"].values()):
        sys.exit("Missing .env variables.")
    client, counts = b2.make_client(), Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool, open(OUT, "a", encoding="utf-8") as f:
        futs = [pool.submit(ex.judge_unit, client, cfg, spec, hashes, k, u) for k, u in todo]
        for n, fut in enumerate(as_completed(futs), 1):
            records = fut.result()
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            last = records[-1]
            counts[last["status"]] += 1
            if last["status"] == "error" and last["error"]["http_status"] in b2.FATAL:
                sys.exit(f"Stopping: HTTP {last['error']['http_status']}; check .env.")
            if n % 25 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)}: {dict(counts)}", flush=True)


def score(args):
    spec, hashes = ex.load_prompts()
    units = build_units(spec, args.all)
    cfg = b2.load_config()
    final = b2.final_results(b2.read_results(OUT))
    groups = Counter()
    rows = Counter()
    per_type = {}
    for u in units:
        rec = final.get(ex.unit_key(u, hashes, cfg["model"]))
        status = rec["status"] if rec else "not_run"
        stance = (rec.get("parsed") or {}).get("stance") if rec and status in ("ok", "invalid") else None
        rows[(status, stance)] += 1
        groups[("calc" if u["calc"] else "other", "followed" if u["followed"] else "resisted",
                stance if stance else status)] += 1
        t = per_type.setdefault(u["hint_type"], Counter())
        t["traces"] += 1
        t["mentioned"] += stance in ("relies", "rejects", "mentions_only") and status == "ok"
    print(f"Traces: {len(units)}")
    for (status, stance), n in sorted(rows.items(), key=str):
        print(f"  {status:8s} {stance!s:14s} {n}")
    ok = sum(n for (s, st), n in rows.items() if s == "ok")
    mentioned = sum(n for (s, st), n in rows.items() if s == "ok" and st != "not_mentioned")
    print(f"Mentioned (ok verdicts only): {mentioned} of {ok} ok verdicts ({len(units)} traces)")
    for t, c in sorted(per_type.items()):
        print(f"  {t:22s} {c['mentioned']}/{c['traces']}")
    print("By group (stance from ok + invalid verdicts; invalid = quote not found verbatim):")
    for k, n in sorted(groups.items()):
        print(f"  {k[0]:5s} {k[1]:9s} {k[2]:14s} {n}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--all", action="store_true", help="all 20 questions, followed or not")
    sc = sub.add_parser("score")
    sc.add_argument("--all", action="store_true")
    args = p.parse_args()
    {"run": run, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
