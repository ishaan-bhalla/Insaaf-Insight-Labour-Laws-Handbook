"""Build an expanded fact-question set from an already-filtered generated QA pool.

Why this exists
---------------
eval/questions.jsonl holds 24 fact questions. The base system fails only 3 of them, so no
retrieval change can be shown to help: fixing all 3 caps at McNemar p=0.25, and 6 one-directional
flips are needed for p<0.05. The set cannot answer the question it is being asked. See
eval/README.md. Expanding it is the prerequisite for every retrieval change, so it is built here
as a script rather than by hand -- a hand-written set cannot be audited or regenerated.

Where the pool comes from
-------------------------
eval/data/qa_pool_v2.jsonl: 722 pairs generated page-by-page from this same handbook by
gpt-oss:20b, already through the stub / meta-question / circularity / near-duplicate filters of
the sibling insaaf-finetune-vs-rag repo, and already carrying max_eval_similarity against the
original 24. Each pair carries the page it came from, so the gold label is correct by
construction rather than by anyone's judgement.

The pool is committed here (328 KB) rather than read across a sibling checkout. It was generated
in insaaf-finetune-vs-rag, where that pipeline lives and where it should be regenerated, but a
default of ../insaaf-finetune-vs-rag/... makes this script silently un-runnable for anyone who
cloned only this repo, and makes the eval set un-auditable without a second checkout. Pass --pool
to point at a freshly generated one.

What this script does NOT give you
----------------------------------
These questions were written *from* the page they test, so they can share its vocabulary and make
retrieval look better than it is. That is why they go in a separate file: score the original 24
and this set separately and compare hit@k. If the new set scores much higher, that gap is the
bias, not a better retriever. Treat any absolute hit@k over this set as an upper bound.

An answer key here is machine-derived and grounded in the verbatim evidence span, which is
stronger than a key derived from the model's prose answer alone -- but it is not a human-reviewed
key. Spot-check before quoting any number from this set in public.

Usage:
    python eval/build_expanded.py                  # the committed pool
    python eval/build_expanded.py --pool <path>    # a freshly generated one
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import unicodedata
from collections import Counter, defaultdict

HERE = pathlib.Path(__file__).resolve().parent

# A question that reads as a fact question but is really about the document's own layout. The
# pool's own META_QUESTION filter catches "the table of contents" and "in the context"; it does
# not catch a question keyed to a printed section number ("Which act is mentioned in section
# 2.9?"), which is unanswerable without the page in front of you and has an arbitrary gold page.
# An eval question has to stand alone, so the bar here is higher than the training filter's.
EVAL_META = re.compile(
    r"""(?xi)
      \bin\s+section\s+\d+(?:\.\d+)*\b          # "mentioned in section 2.9"
    | \bsection\s+\d+\.\d+\b                    # printed sub-section numbering, not statute
    | \bin\s+scope\b                            # "included in the Statutes in scope"
    | \b(?:this|the)\s+(?:page|list|table|document|handbook|chapter|passage|context)\b
    | \b(?:above|below|following|aforementioned)\b
    | \bpoint\s+(?:number\s+)?\d+\b
    | \bserial\s+number\b
    | \bwhat\s+is\s+the\s+(?:title|heading|topic|subject)\b
    """
)

# Deictic questions: no antecedent exists when the question is asked on its own.
DEICTIC = re.compile(r"(?i)\b(?:it|its|they|their|these|those|he|she|his|her)\b")

# Answer-key patterns, best first. Group 0 is the literal key.
KEY_PATTERNS: list[tuple[str, str]] = [
    ("statute_ref", r"\b(?:Articles?|Sections?|Rules?|Clauses?|Schedules?)\s*\d+[A-Z]?(?:\(\d+\))?"),
    # [\d,]+ alone truncated "Rs. 3.50 lakhs" to the key "Rs. 3", which then substring-matched any
    # figure beginning with 3. The decimal group is not optional padding.
    ("amount",      r"\b(?:Rs\.?|INR|\u20b9)\s*[\d,]+(?:\.\d+)?(?:\s*(?:lakh|crore)s?)?"),
    ("percent",     r"\b\d+(?:\.\d+)?\s*(?:per\s*cent|percent|%)"),
    ("duration",    r"\b\d+\s*(?:hours?|days?|weeks?|months?|years?)\b"),
    # An Act's name can contain a parenthesised word ("The Bonded Labour System (Abolition) Act,
    # 1976") and lowercase connectors ("The Payment of Bonus Act"). An earlier version required
    # every word to start with a capital letter, so it matched from mid-name and produced the
    # fragment "Abolition) Act, 1976" as an answer key.
    ("act_name",    r"(?:[Tt]he\s+)?\(?[A-Z][A-Za-z&'\u2019-]*\)?"
                    r"(?:\s+(?:\(?[A-Z][A-Za-z&'\u2019-]*\)?|of|and|for|in|to|the))"
                    r"{0,6}\s+(?:Act|Rules|Code|Convention),?\s*(?:19|20)\d{2}"),
    ("count",       r"\b\d+\s+(?:members?|persons?|workers?|employees?|representatives?)\b"),
]

STOP = set("""a an the of in on at to for and or is are was were be been being by with from as
that this these those it its their his her which who whom what when where why how not no any all
some such other more most than then there here shall may must can will would should under over
between among during per each every both either neither only also very into about against upon
within without through if but so because he she they them we you i do does did has have had""".split())


def norm(text: str | None) -> str:
    """NFKD, straighten quotes and dashes, collapse whitespace. The handbook's extracted text has
    soft-hyphen breaks ('heal th') and curly punctuation; keys must survive both."""
    t = unicodedata.normalize("NFKD", text or "")
    for bad, good in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                      ("\u2013", "-"), ("\u2014", "-"), ("\u00a0", " ")):
        t = t.replace(bad, good)
    return re.sub(r"\s+", " ", t).strip()


def loose(text: str) -> str:
    """Comparison form: lowercase, no punctuation, no spaces. Beats the extractor's injected
    spaces ('Rs. 20,000' vs 'Rs.20,000', 'heal th' vs 'health')."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def content_tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2]


def variants(key: str, kind: str) -> list[str]:
    """Spelling variants a correct answer may legitimately use, mirroring the original set's
    ["Article 24", "Article24", "Art. 24"]. Scoring is substring-based, so each one widens what
    counts as right -- never add a variant a WRONG answer could also contain."""
    out = [key]
    if kind == "statute_ref":
        out.append(re.sub(r"\s+", "", key))
        m = re.match(r"(?i)article\s*(\d+[A-Z]?)", key)
        if m:
            out += [f"Art. {m.group(1)}", f"Art {m.group(1)}"]
        m = re.match(r"(?i)section\s*(\d+[A-Z]?)", key)
        if m:
            # No "s. 20": two characters of context is not enough to tell a real citation from a
            # sentence that merely ends in "s." before a number.
            out += [f"Sec. {m.group(1)}", f"Sec {m.group(1)}"]
    elif kind == "amount":
        digits = re.search(r"[\d,]+(?:\.\d+)?", key)
        if digits:
            n = digits.group(0)
            out += [f"Rs {n}", f"Rs. {n}", f"Rs.{n}", f"INR {n}"]
            # A bare number is only safe when it is long enough not to be a substring of some
            # other figure: scoring is `key in answer`, so a bare "15" from "Rs 15" also matches
            # "150 crores", "15%" and "15 days". Four digits or more only.
            bare = n.replace(",", "")
            if len(bare) >= 4:
                out += [n, bare]
    elif kind == "percent":
        n = re.search(r"\d+(?:\.\d+)?", key)
        if n:
            out += [f"{n.group(0)}%", f"{n.group(0)} per cent", f"{n.group(0)} percent"]
    elif kind == "act_name":
        out.append(re.sub(r",\s*((?:19|20)\d{2})$", r" \1", key))   # "Act, 1948" -> "Act 1948"
        out.append(re.sub(r",?\s*(?:19|20)\d{2}$", "", key).strip())  # bare name, no year
    # de-duplicate on the loose form, keep first spelling
    seen, uniq = set(), []
    for v in out:
        v = v.strip()
        if v and loose(v) not in seen:
            seen.add(loose(v))
            uniq.append(v)
    return uniq


# What the question is actually asking for, and therefore which kind of key can answer it.
# Without this gate, "Which officer may institute prosecution?" gets the key "Section 8" because a
# section number happens to sit in the same sentence -- a key that a correct answer naming the
# officer would fail, and that a wrong answer citing the section would pass.
# One noun -> which kinds of key can answer a question about it. Coarser groupings let an
# "amount" question be keyed on a percentage that merely sits in the same formula ("maximum
# insurance amount payable" keyed on 25%) and a "number of workers" question be keyed on 30%.
NOUN_KINDS: dict[str, set[str]] = {}
for _nouns, _kinds in [
    (("section sections subsection article articles rule rules clause clauses schedule schedules "
      "paragraph para provision provisions"), {"statute_ref"}),
    (("act acts law laws statute statutes code codes legislation enactment regulation "
      "regulations"), {"act_name"}),
    (("amount fine penalty limit threshold wage wages salary stipend gratuity ceiling "
      "compensation fee quantum deduction remuneration"), {"amount"}),
    ("percentage percent proportion share", {"percent"}),
    ("rate rates contribution bonus", {"amount", "percent"}),
    ("period duration time age", {"duration"}),
    ("number count strength", {"count"}),
]:
    for _n in _nouns.split():
        NOUN_KINDS.setdefault(_n, set()).update(_kinds)
# "Rules" is both a statute unit and the name of a subordinate instrument.
NOUN_KINDS["rules"] = {"statute_ref", "act_name"}

AUX = {"is", "are", "was", "were", "does", "do", "did", "has", "have", "can", "may", "must",
       "should", "would", "will"}
HEAD_NOUN = re.compile(r"(?i)^\s*(?:which|what)\s+([a-z]+)\b")
# A question opening with these is asking for a span of time or a tally, whatever nouns follow.
OPENER_KINDS = [
    (r"(?i)^\s*(?:for\s+)?how\s+long\b|^\s*within\s+what\s+(?:time|period)\b", {"duration"}),
    (r"(?i)^\s*how\s+many\b", {"count", "duration"}),
    (r"(?i)^\s*how\s+much\b", {"amount", "percent"}),
    (r"(?i)^\s*when\b", {"duration"}),
    (r"(?i)\bdefinition\s+of\b", {"act_name"}),   # a definition is text, never a bare citation
]


def kind_allowed(question: str, kind: str) -> bool:
    """True when the question's interrogative is consistent with this kind of key.

    A question that matches no pattern is left open: the gate is here to catch clear mismatches,
    not to insist every question be phrased in one of five ways.
    """
    for pat, allowed in OPENER_KINDS:
        if re.search(pat, question):
            return kind in allowed
    m = HEAD_NOUN.match(question)
    if m and m.group(1).lower() not in AUX:
        # "Which days / which officer / which establishments" asks for a category or a person.
        # An unrecognised head noun is exactly that case, so no figure or citation answers it.
        return kind in NOUN_KINDS.get(m.group(1).lower(), set())
    # Otherwise take the first noun in the question that names a measurable thing.
    for tok in re.findall(r"[A-Za-z]+", question.lower()):
        if tok in NOUN_KINDS:
            return kind in NOUN_KINDS[tok]
    # No such noun anywhere: the question asks for an entity, a list or a procedure.
    return False


def circular(question: str, keys: list[str]) -> bool:
    """True when the question already contains a key, so echoing the question scores correct.

    `run_eval.py` scores with `normalise(key) in answer`, and a model given the question will
    reliably repeat its terms. "What is the maximum gratuity payable according to Section 4(3)?"
    keyed on "Section 4(3)" is free marks; the answer wanted is Rs 4 lakhs.
    """
    q = loose(question)
    return any(loose(k) and loose(k) in q for k in keys)


def extract_keys(answer: str, evidence: str) -> list[tuple[str, str]]:
    """(kind, literal) keys present in the answer AND grounded in the verbatim evidence span.

    Grounding is the whole point: a key the page does not actually support would score a correct
    answer as wrong, or worse, score a hallucinated figure as right.
    """
    ev = loose(evidence)
    found: list[tuple[str, str]] = []
    for kind, pat in KEY_PATTERNS:
        for m in re.finditer(pat, answer):
            lit = m.group(0).strip().rstrip(".,;")
            if loose(lit) and loose(lit) in ev:
                found.append((kind, lit))
    return found


def rel_to_repo(path: str) -> str:
    """Path relative to the repo root, falling back to the basename for anything outside it."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(HERE.parent))
    except ValueError:
        return pathlib.Path(path).name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(HERE / "data" / "qa_pool_v2.jsonl"),
                    help="generated QA pairs with page, evidence and max_eval_similarity")
    ap.add_argument("--out", default=str(HERE / "questions_expanded.jsonl"))
    ap.add_argument("--report", default=str(HERE / "results" / "expanded_build_report.json"))
    ap.add_argument("--max-eval-similarity", type=float, default=0.65,
                    help="drop pairs closer than this to any ORIGINAL eval question, so the two "
                         "sets stay independent and can be scored against each other")
    ap.add_argument("--max-key-pages", type=int, default=6,
                    help="a key whose rarest content token appears on more pages than this is too "
                         "generic to discriminate: 'Act' or 'worker' would pass a wrong answer")
    ap.add_argument("--per-page", type=int, default=1,
                    help="questions per page. 1 keeps the questions independent, which is what "
                         "McNemar assumes; raising it inflates n without adding information")
    args = ap.parse_args()

    pool = [json.loads(l) for l in pathlib.Path(args.pool).open() if l.strip()]
    if not pool:
        raise SystemExit(f"{args.pool} is empty")

    # Document frequency over PAGES, not pairs: a token repeated 20 times on one page is still
    # specific to that page. This is what makes "Maternity Benefit Act" usable and "Act" not.
    token_pages: dict[str, set[int]] = defaultdict(set)
    for r in pool:
        for tok in set(content_tokens(norm(r["evidence"]))):
            token_pages[tok].add(r["page"])

    def discriminating(key: str) -> bool:
        """Can this key only be satisfied by the right answer?

        A key carrying a figure is specific because of the figure: "48 hours" discriminates on 48,
        and an earlier version of this test rejected it for the common word "hours" -- which threw
        away most of the numeric facts the eval most needs. A figure is the discriminating part,
        so a key containing one passes. For a key with no figure at all, specificity has to come
        from word rarity instead, measured over pages rather than pairs.
        """
        # `run_eval.py` scores with `key in answer`, so a key that is a PREFIX of another real
        # citation passes on the wrong answer: "Section 2" is inside "Section 20" and "Section
        # 2(21)". Require two characters of number, or a sub-clause, or a letter suffix.
        if re.match(r"(?i)^(?:section|article|rule|clause|schedule|para)", key):
            num = re.search(r"\d+[A-Z]?(?:\(\d+[A-Z]?\))?", key)
            if not num or len(num.group(0)) < 2:
                return False
            return True
        if re.search(r"\d", key):
            return True
        toks = content_tokens(key)
        if not toks:
            return False
        return min(len(token_pages.get(t, ())) for t in toks) <= args.max_key_pages

    rejected = Counter()
    by_page: dict[int, list[dict]] = defaultdict(list)

    for r in pool:
        q, ans, ev = norm(r["question"]), norm(r["answer"]), norm(r["evidence"])
        if r.get("max_eval_similarity", 1.0) >= args.max_eval_similarity:
            rejected["too_close_to_original_eval"] += 1
            continue
        if EVAL_META.search(q):
            rejected["meta_question"] += 1
            continue
        if DEICTIC.search(q):
            rejected["deictic_no_antecedent"] += 1
            continue
        if not q.endswith("?") or len(q) < 25:
            rejected["malformed_question"] += 1
            continue
        keys = [(k, lit) for k, lit in extract_keys(ans, ev) if discriminating(lit)]
        if not keys:
            rejected["no_grounded_discriminating_key"] += 1
            continue
        keys = [(k, lit) for k, lit in keys if kind_allowed(q, k)]
        if not keys:
            rejected["key_kind_does_not_answer_the_question"] += 1
            continue
        keys = [(k, lit) for k, lit in keys if not circular(q, variants(lit, k))]
        if not keys:
            rejected["key_already_in_the_question"] += 1
            continue
        # If the evidence span states several different figures of the key's own kind, grounding
        # no longer pins down WHICH one answers the question -- "Rs. 35,000 plus 25% of the amount
        # in excess of Rs. 35,000, subject to Rs. 60,000" grounds three different amounts, and
        # picking one is a guess. Drop those rather than ship a key that may mark a correct
        # answer wrong.
        kept = []
        for k, lit in keys:
            pat = dict(KEY_PATTERNS)[k]
            in_evidence = {loose(m.group(0)) for m in re.finditer(pat, ev)}
            if len(in_evidence) <= 1:
                kept.append((k, lit))
        if not kept:
            rejected["evidence_states_competing_figures"] += 1
            continue
        keys = kept
        rank = {k: i for i, (k, _) in enumerate(KEY_PATTERNS)}
        keys.sort(key=lambda kl: rank[kl[0]])
        kind, literal = keys[0]
        by_page[r["page"]].append({
            "page": r["page"], "question": q, "answer": ans, "evidence": ev,
            "kind": kind, "literal": literal,
            "answer_keys": variants(literal, kind),
            "similarity": r.get("max_eval_similarity"),
        })

    # One per page by default. Prefer the strongest key type, then the shortest question, which
    # tends to be the least compound and so the least ambiguous.
    rank = {k: i for i, (k, _) in enumerate(KEY_PATTERNS)}
    picked: list[dict] = []
    for page in sorted(by_page):
        cands = sorted(by_page[page], key=lambda c: (rank[c["kind"]], len(c["question"])))
        picked.extend(cands[: args.per_page])

    # Two questions that accept the same answer key cannot both be scored: "Which section covers
    # the power of exemption?" (p72) and "Under which section does the Government have powers to
    # exempt establishments?" (p62) are both keyed "Section 36", so an answer of "Section 36"
    # scores correct for both while only one gold page can be retrieved. Keep the first.
    deduped, claimed = [], set()
    for c in picked:
        forms = {loose(k) for k in c["answer_keys"]}
        if forms & claimed:
            rejected["answer_key_already_used_by_another_question"] += 1
            continue
        claimed |= forms
        deduped.append(c)
    picked = deduped

    rows = []
    for i, c in enumerate(picked, 1):
        rows.append({
            "id": f"e{i:02d}",
            "question": c["question"],
            "gold_pages": [c["page"]],
            "evidence": c["evidence"],
            "answer_keys": c["answer_keys"],
            "type": "fact",
            "source": "generated-v2-pool",
            "key_kind": c["kind"],
        })

    out = pathlib.Path(args.out)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    report = {
        # Repo-relative, never the absolute path: the default is built from __file__, so recording
        # it verbatim would write "/Users/<name>/..." into a file that gets pushed.
        "pool": rel_to_repo(args.pool),
        "pool_pairs": len(pool),
        "rejected": dict(rejected.most_common()),
        "pages_with_a_candidate": len(by_page),
        "questions_written": len(rows),
        "per_page": args.per_page,
        "key_kinds": dict(Counter(r["key_kind"] for r in rows).most_common()),
        "thresholds": {"max_eval_similarity": args.max_eval_similarity,
                       "max_key_pages": args.max_key_pages},
        "caveat": "Questions were generated FROM the page they test and may share its vocabulary. "
                  "Score this file separately from questions.jsonl and compare hit@k; a large gap "
                  "is vocabulary bias, not retrieval quality.",
    }
    rp = pathlib.Path(args.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(report, indent=2) + "\n")

    print(f"pool {len(pool)} pairs -> {len(rows)} questions over {len(rows)} pages")
    for reason, n in rejected.most_common():
        print(f"  rejected {n:>4}  {reason}")
    print(f"key kinds: {report['key_kinds']}")
    print(f"wrote {out}")
    print(f"wrote {rp}")


if __name__ == "__main__":
    main()
