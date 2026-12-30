"""
Score Insaaf Insight on eval/questions.jsonl.

    python eval/run_eval.py            # uses GROQ_API_KEY if set, else local Ollama
    EVAL_QUESTIONS=eval/questions.jsonl,eval/questions_expanded.jsonl python eval/run_eval.py

The default is the original 24 fact questions plus 6 refusal tests, which is what every
published number in README.md was measured on. Adding questions_expanded.jsonl brings the
total to 56 fact questions; accuracy is then also broken out per file, because the expanded
questions were generated from the pages they test and have to be readable separately. See
eval/README.md.

Reports retrieval hit@k (a gold page among the retrieved pages), answer accuracy
(the answer contains one of the answer keys), refusals on out-of-scope questions,
whether pages cited inside the answer were actually retrieved, and latency and tokens.
"""
import json
import os
import re
import sys
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from main import (CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL, TOP_K,
                  answer_with_stats, get_vector_store)


def pct(values, p):
    values = sorted(v for v in values if v is not None)
    return round(values[min(len(values) - 1, int(p * len(values)))]) if values else None


def normalise(text: str) -> str:
    """Lower-case and replace the narrow/no-break spaces and non-breaking hyphens models often emit."""
    for odd, plain in (("\u202f", " "), ("\u00a0", " "), ("\u2009", " "), ("\u2011", "-"), ("\u2010", "-")):
        text = text.replace(odd, plain)
    return " ".join(text.split()).lower()


def wilson(k: int, n: int) -> tuple[float, float]:
    """95% Wilson score interval. Normal-approximation CIs are badly wrong near 0 and 1,
    and this eval lives near 1, so use Wilson rather than k/n +/- 1.96*sqrt(p(1-p)/n)."""
    if n == 0:
        return (0.0, 0.0)
    from math import sqrt
    z, p = 1.96, k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar p-value for paired binary outcomes on the same questions.

    Only the discordant pairs carry information: questions both runs get right (or both
    get wrong) say nothing about which run is better. With few discordant pairs the test
    cannot reach significance at all -- 5 one-directional flips give p=0.0625, so a
    24-question set whose baseline fails 3 cannot demonstrate ANY retrieval improvement.
    That is a property of the eval set's size, not of the change being tested.
    """
    from math import comb
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n, 1.0)


def compare_to_previous(rows: list, results_dir: str, this_file: str) -> dict | None:
    """Paired comparison against the most recent earlier result file, if there is one."""
    import glob
    prior = sorted(f for f in glob.glob(os.path.join(results_dir, "run_*.json"))
                   if os.path.abspath(f) != os.path.abspath(this_file))
    if not prior:
        return None
    previous = prior[-1]
    with open(previous) as f:
        old = {r["id"]: r for r in json.load(f).get("rows", []) if r.get("type") == "fact"}
    new = {r["id"]: r for r in rows if r.get("type") == "fact" and "error" not in r}
    shared = sorted(set(old) & set(new))
    if not shared:
        return None
    gained = [i for i in shared if new[i].get("correct") and not old[i].get("correct")]
    lost = [i for i in shared if old[i].get("correct") and not new[i].get("correct")]
    p = mcnemar_exact(len(gained), len(lost))
    return {
        "compared_with": os.path.basename(previous),
        "questions_compared": len(shared),
        "gained": gained,
        "lost": lost,
        "delta": len(gained) - len(lost),
        "mcnemar_p": round(p, 4),
        "verdict": ("significant at p<0.05" if p < 0.05
                    else "NOT distinguishable from noise -- do not report as an improvement"),
    }


def cited_pages(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\b(?:p|pp|page|pages)\.?\s*(\d{1,3})", answer, re.IGNORECASE)}


# Comma-separated so a run can be scored over several question files without editing code.
# Kept as an env var rather than argparse to match main.py's TOP_K/CHUNK_SIZE convention.
QUESTION_FILES = [f.strip() for f in
                  os.getenv("EVAL_QUESTIONS", "eval/questions.jsonl").split(",") if f.strip()]
items = []
for _path in QUESTION_FILES:
    with open(os.path.join(ROOT, _path)) as f:
        for line in f:
            if line.strip():
                _item = json.loads(line)
                _item["_file"] = os.path.basename(_path)
                items.append(_item)
if len({i["id"] for i in items}) != len(items):
    raise SystemExit(f"duplicate question ids across {QUESTION_FILES}; ids must be unique")

get_vector_store()  # build the index before timing anything
rows = []
for item in items:
    try:
        result = answer_with_stats(item["question"])
    except Exception as e:
        print(f"{item['id']}: ERROR {e}")
        rows.append({"id": item["id"], "type": item["type"], "file": item["_file"],
                     "error": str(e)})
        continue
    answer = normalise(result["answer"])
    row = {
        "id": item["id"],
        "type": item["type"],
        "file": item["_file"],
        "answer": result["answer"],
        "found": result["found"],
        "retrieved_pages": result["retrieved_pages"],
        "llm_ms": result["llm_ms"],
        "retrieval_ms": result["retrieval_ms"],
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
        "model": result["model"],
    }
    if item["type"] == "fact":
        row["retrieval_hit"] = any(p in result["retrieved_pages"] for p in item["gold_pages"])
        row["correct"] = result["found"] and any(normalise(k) in answer for k in item["answer_keys"])
        cites = cited_pages(result["answer"])
        row["cites_unretrieved_page"] = bool(cites - set(result["retrieved_pages"]))
    else:
        row["correct"] = not result["found"]
    rows.append(row)
    print(f"{item['id']}: {'ok ' if row['correct'] else 'MISS'} found={result['found']} pages={result['retrieved_pages']} "
          f"{result['llm_ms']} ms | {result['answer'][:90]!r}")

facts = [r for r in rows if r["type"] == "fact" and "error" not in r]
oos = [r for r in rows if r["type"] == "out_of_scope" and "error" not in r]
answered = [r for r in rows if "error" not in r]
summary = {
    "date": date.today().isoformat(),
    "model": next((r["model"] for r in answered if r["model"]), None),
    "top_k": TOP_K,
    "questions": len(items),
    "errors": len(rows) - len(answered),
    "retrieval_hit_at_k": f"{sum(r['retrieval_hit'] for r in facts)}/{len(facts)}",
    "answer_accuracy": f"{sum(r['correct'] for r in facts)}/{len(facts)}",
    "accuracy_when_retrieval_hit": f"{sum(r['correct'] for r in facts if r['retrieval_hit'])}/{sum(r['retrieval_hit'] for r in facts)}",
    # A refusal after retrieval missed the page is CORRECT behaviour, not a generator fault.
    # Reporting both together (the old "false_refusals") overstated the generator's error
    # rate threefold: of 3 refusals on 23 Oct 2026, only q09 had its gold page retrieved.
    "refused_despite_hit": f"{sum(not r['found'] and r['retrieval_hit'] for r in facts)}/{len(facts)}",
    "refused_after_miss": f"{sum(not r['found'] and not r['retrieval_hit'] for r in facts)}/{len(facts)}",
    "refusals_total": f"{sum(not r['found'] for r in facts)}/{len(facts)}",
    "out_of_scope_declined": f"{sum(r['correct'] for r in oos)}/{len(oos)}",
    "answers_citing_unretrieved_pages": f"{sum(r['cites_unretrieved_page'] for r in facts)}/{len(facts)}",
    "accuracy_95ci": wilson(sum(r["correct"] for r in facts), len(facts)),
    "retrieval": {"chunk_size": CHUNK_SIZE, "chunk_overlap": CHUNK_OVERLAP, "top_k": TOP_K,
                  "embed_model": EMBED_MODEL},
    "question_files": QUESTION_FILES,
    # Per file, because questions_expanded.jsonl was generated FROM the pages it tests. Pooling
    # it with the hand-written originals would hide any vocabulary advantage inside one rate.
    # Measured on 30 Dec 2026 it is the HARDER half (hit@3 22/32 against the originals' 21/24),
    # so the two can be read together -- but that has to stay visible, not assumed.
    "per_file": {
        name: {
            "answer_accuracy": f"{sum(r['correct'] for r in facts if r['file'] == name)}"
                               f"/{sum(1 for r in facts if r['file'] == name)}",
            "retrieval_hit_at_k": f"{sum(r['retrieval_hit'] for r in facts if r['file'] == name)}"
                                  f"/{sum(1 for r in facts if r['file'] == name)}",
        }
        for name in dict.fromkeys(r["file"] for r in facts)
    },
    "llm_ms_p50": pct([r["llm_ms"] for r in answered], 0.5),
    "llm_ms_p95": pct([r["llm_ms"] for r in answered], 0.95),
    "retrieval_ms_p50": pct([r["retrieval_ms"] for r in answered], 0.5),
    "avg_input_tokens": round(sum(r["input_tokens"] or 0 for r in answered) / max(len(answered), 1)),
    "avg_output_tokens": round(sum(r["output_tokens"] or 0 for r in answered) / max(len(answered), 1)),
}
out = os.path.join(ROOT, "eval", "results", f"run_{summary['date']}.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
comparison = compare_to_previous(rows, os.path.dirname(out), out)
if comparison:
    summary["vs_previous_run"] = comparison
with open(out, "w") as f:
    json.dump({"summary": summary, "rows": rows}, f, indent=2)
print(json.dumps(summary, indent=2))
if comparison:
    print(f"\nvs {comparison['compared_with']}: delta {comparison['delta']:+d} "
          f"(gained {comparison['gained']}, lost {comparison['lost']}), "
          f"McNemar p={comparison['mcnemar_p']}")
    print(f"  {comparison['verdict']}")
print(f"Saved {out}")
