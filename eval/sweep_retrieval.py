"""
Sweep retrieval settings against eval/questions.jsonl. No LLM is involved.

    python eval/sweep_retrieval.py                 # the default grid
    python eval/sweep_retrieval.py --sizes 400,500 --ks 3,5

Retrieval is deterministic, so this is cheap, repeatable and free: it needs no API
key, no Ollama and no GPU. It reports hit@k, the share of fact questions where a
gold page is among the retrieved pages.

Why this is the metric worth tuning: accuracy-given-hit is already 18/21, so a
question whose gold page is retrieved is usually answered correctly. Nearly every
remaining point is a page that retrieval never surfaced.

Pass several question files to score them side by side:

    python eval/sweep_retrieval.py --questions eval/questions.jsonl,eval/questions_expanded.jsonl

Each file is reported separately as well as pooled, which is the check the expanded
set needs: its questions were generated FROM the pages they test, so they may share
page vocabulary and score higher than the hand-written originals for reasons that
have nothing to do with the retriever. A large per-file gap is that bias. A small
one means the expanded set can be pooled with the originals and trusted.

Read the power note in eval/README.md before acting on any single number.
"""
import argparse
import json
import os
import sys
import warnings
from math import comb

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

PDF_PATH = "A Handbook on Employee Relations and Labour Laws in India.pdf"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def mcnemar_exact(gained: int, lost: int) -> float:
    """Two-sided exact McNemar. Only the questions whose outcome flipped carry information, so a
    config that gains 8 and loses 1 is tested on 9 observations, not on 56."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="300,400,500,600,800,1000",
                    help="comma-separated chunk sizes; overlap is 20%% of each")
    ap.add_argument("--ks", default="3,5", help="comma-separated top-k values")
    ap.add_argument("--mmr", action="store_true", help="also score max-marginal-relevance retrieval")
    ap.add_argument("--out", default="eval/results/retrieval_sweep.json")
    ap.add_argument("--baseline", default="1000/200 k=3",
                    help="config to test the others against, as it is labelled in the table; "
                         "defaults to the production setting in main.py")
    ap.add_argument("--questions", default="eval/questions.jsonl",
                    help="comma-separated question files; each is also scored on its own")
    args = ap.parse_args()

    from langchain_community.document_loaders import PyPDFLoader
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores.faiss import FAISS
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    files = [f.strip() for f in args.questions.split(",") if f.strip()]
    facts = []
    for path in files:
        with open(path) as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item["type"] == "fact":
                        item["_file"] = os.path.basename(path)
                        facts.append(item)
    if not facts:
        raise SystemExit(f"no fact questions in {files}")
    dupe_ids = {i["id"] for i in facts}
    if len(dupe_ids) != len(facts):
        raise SystemExit("duplicate question ids across the given files; ids must be unique")

    docs = PyPDFLoader(PDF_PATH).load()
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    print(f"{len(docs)} pages, {len(facts)} fact questions from {len(files)} file(s), "
          f"embeddings {EMBED_MODEL}\n")

    sizes = [int(s) for s in args.sizes.split(",")]
    ks = [int(k) for k in args.ks.split(",")]
    rows = []
    for size in sizes:
        overlap = int(size * 0.2)
        chunks = RecursiveCharacterTextSplitter(chunk_size=size,
                                                chunk_overlap=overlap).split_documents(docs)
        store = FAISS.from_documents(chunks, embeddings)
        modes = [False, True] if args.mmr else [False]
        for k in ks:
            for mmr in modes:
                misses = []
                for item in facts:
                    got = (store.max_marginal_relevance_search(item["question"], k=k, fetch_k=20)
                           if mmr else store.similarity_search(item["question"], k=k))
                    pages = sorted({d.metadata.get("page", 0) + 1 for d in got})
                    if not any(p in pages for p in item["gold_pages"]):
                        misses.append({"id": item["id"], "retrieved": pages,
                                       "gold": item["gold_pages"]})
                hit = len(facts) - len(misses)
                label = f"{size}/{overlap} k={k}{' MMR' if mmr else ''}"
                missed_ids = {m["id"] for m in misses}
                # Per file, so vocabulary bias in a generated set cannot hide inside a pooled rate.
                per_file = {}
                for path in files:
                    name = os.path.basename(path)
                    grp = [i for i in facts if i["_file"] == name]
                    g_hit = sum(1 for i in grp if i["id"] not in missed_ids)
                    per_file[name] = f"{g_hit}/{len(grp)}"
                rows.append({"chunk_size": size, "chunk_overlap": overlap, "k": k, "mmr": mmr,
                             "chunks": len(chunks), "hit_at_k": f"{hit}/{len(facts)}",
                             "hit_at_k_per_file": per_file, "misses": misses})
                detail = "  ".join(f"{n}={v}" for n, v in per_file.items()) if len(files) > 1 else ""
                print(f"  {label:<20} chunks={len(chunks):4d}  hit@{k}={hit:2d}/{len(facts)}"
                      f"  {detail}  misses={sorted(missed_ids)}", flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"embed_model": EMBED_MODEL, "pages": len(docs),
                   "question_files": files, "fact_questions": len(facts),
                   "results": rows}, f, indent=2)
    best = max(rows, key=lambda r: int(r["hit_at_k"].split("/")[0]))
    print(f"\nbest in this grid: {best['chunk_size']}/{best['chunk_overlap']} k={best['k']} "
          f"-> {best['hit_at_k']}")

    # A higher hit@k is not an improvement until it is tested. Each config is scored on the same
    # questions as the baseline, so exact McNemar on the questions whose outcome FLIPPED is the
    # right test, and the raw gap in the table above is not.
    base_label = f"{args.baseline}"
    base = next((r for r in rows
                 if f"{r['chunk_size']}/{r['chunk_overlap']} k={r['k']}" == base_label
                 and not r["mmr"]), None)
    if base is None:
        print(f"\n(baseline {base_label} is not in this grid; skipping significance)")
    else:
        base_miss = {m["id"] for m in base["misses"]}
        print(f"\nagainst the baseline {base_label} (exact McNemar on the flipped questions):")
        tested = 0
        for r in rows:
            label = f"{r['chunk_size']}/{r['chunk_overlap']} k={r['k']}{' MMR' if r['mmr'] else ''}"
            if label == base_label:
                continue
            miss = {m["id"] for m in r["misses"]}
            gained, lost = base_miss - miss, miss - base_miss
            pv = mcnemar_exact(len(gained), len(lost))
            tested += 1
            verdict = "p<0.05 nominal" if pv < 0.05 else "not significant"
            print(f"  {label:<20} {base['hit_at_k']} -> {r['hit_at_k']:<7} "
                  f"gained {len(gained):>2}  lost {len(lost):>2}  p={pv:.4f}  {verdict}")
            r["vs_baseline"] = {"baseline": base_label, "gained": sorted(gained),
                                "lost": sorted(lost), "mcnemar_p": round(pv, 5)}
        print(f"\n  {tested} configurations were tried. A nominal p below 0.05 here is the best of")
        print(f"  {tested}, so multiply it by {tested} (Bonferroni) before believing it: that is what")
        print("  separates finding a real setting from finding the luckiest one. To test a config")
        print("  honestly, pick it on one question file and re-test it on another with --questions.")
    print("Treat a single best config with suspicion: see the power note in eval/README.md.")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
