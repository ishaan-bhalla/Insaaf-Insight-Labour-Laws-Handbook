# Evaluation

Two question files.

`questions.jsonl` — 30 hand-written questions: 24 factual ones spread across the handbook
(pages 6-89), each with its gold page(s), a verbatim supporting snippet and short answer
keys, plus 6 questions the handbook does not cover, where declining is correct. **Every
number published in the project README was measured on this file alone**, and it stays
the default so those numbers remain reproducible.

`questions_expanded.jsonl` — 32 further fact questions, one per page across 32 pages the
original set never touched, built by `build_expanded.py` from an already-filtered pool of
722 generated pairs. Each gold page is correct by construction (the question was written
from that page) and each answer key is grounded in the verbatim evidence span.

```bash
python eval/run_eval.py          # scores the app end to end (needs Groq or Ollama)
python eval/sweep_retrieval.py   # retrieval only: no LLM, no API key, deterministic

# both files together: 56 fact questions
EVAL_QUESTIONS=eval/questions.jsonl,eval/questions_expanded.jsonl python eval/run_eval.py
python eval/sweep_retrieval.py --questions eval/questions.jsonl,eval/questions_expanded.jsonl

python eval/build_expanded.py --pool ../insaaf-finetune-vs-rag/data/qa_clean_v2.jsonl
```

## Read this before acting on any number here

**`questions.jsonl` on its own cannot detect a retrieval improvement**, and pooling
`questions_expanded.jsonl` with it only just can. That is a structural limit of a set this
size, not a comment on any particular change.

Results on the same questions are *paired*, so the right test is McNemar's, and only the
questions whose outcome flips carry information. The exact two-sided p-value for a
one-directional flip is `2 / 2^n`:

| Questions that flip, all one way | p |
|---|---|
| 1 | 1.000 |
| 3 | 0.250 |
| 5 | 0.0625 |
| **6** | **0.0312** |

So **six** questions must change before anything clears p < 0.05. On `questions.jsonl`
alone the baseline retrieval config fails **three** (`q04`, `q20`, `q21`). Fixing every
single one of them is `gained=3, lost=0`, which is **p = 0.25**. A perfect 24/24 is not
statistically distinguishable from the 21/24 it replaced.

**Pooling in `questions_expanded.jsonl` lifts that ceiling.** On the 56 questions together
the baseline fails **12**, so six one-directional flips are now reachable and a retrieval
change can, for the first time, be tested rather than just scored. What the expansion does
not do is make a change *true* -- see "What the expanded set actually showed" below.

The single-arm interval is just as wide. 95% Wilson intervals on 24 questions:

| Accuracy | 95% CI | Width |
|---|---|---|
| 19/24 | [0.60, 0.91] | 0.31 |
| 21/24 | [0.69, 0.96] | 0.27 |
| 24/24 | [0.86, 1.00] | 0.14 |

The published 19/24 is consistent with true accuracy anywhere from 60% to 91%.

### What follows from that

- **Do not tune retrieval on these 24 questions.** `sweep_retrieval.py` finds that
  400/80 with k=5 scores 24/24 against the default grid's 21/24. That is not a licence to
  change the default: neighbouring chunk sizes score 23/24 (380, 420, 440) and 460 drops
  to 22/24, so the perfect score is a spike on this particular question set rather than a
  plateau, and `q09` flips in and out across sizes with no stable pattern. Picking the
  maximum of a 13-point sweep and reporting its score is selection on the test set.
- **Expand the set before optimising anything.** Done, partly: `questions_expanded.jsonl`
  adds 32, bringing the pooled total to 56 fact questions and the baseline's failures from
  3 to 13. Pages whose facts are stated in prose rather than as a figure or a citation are
  still unrepresented, because no reliable answer key can be machine-derived from them;
  closing that gap needs hand-written questions.
- **A changed dependency can move the headline number on its own.** `pypdf` 6.2.0 and
  7.4.2 extract this PDF differently (264 vs 262 chunks at 1000/200), which alone moves
  hit@3 between 21/24 and 22/24 with no code change. Pin it and report the version.

### What the expanded set actually showed

Measured 30 Dec 2026, chunking 1000/200 with k=3 (the production default), 96 pages,
`pypdf` 6.2.0.

**First, the bias check.** These questions were generated *from* the pages they test, so
the obvious worry was that they share page vocabulary and make retrieval look better than
it is. They do not. They are the **harder** half:

| Question file | hit@3 | |
|---|---|---|
| `questions.jsonl` (hand-written) | 21/24 | 87.5% |
| `questions_expanded.jsonl` (generated) | 23/32 | 71.9% |

The expansion therefore does not flatter the retriever, and the two files can be read
together. `run_eval.py` and `sweep_retrieval.py` both still report them separately, so
this stays checked rather than assumed.

**Second, the retrieval question the old set could not answer.** Against the production
default on the pooled 56:

| Config | hit@k | Gained | Lost | p | |
|---|---|---|---|---|---|
| 300/60 k=5 | 51/56 | 9 | 2 | 0.065 | best of the grid |
| 400/80 k=5 | 50/56 | 7 | 1 | 0.070 | the candidate the old 24 picked |
| 600/120 k=5 | 50/56 | 9 | 3 | 0.146 | |
| 1000/200 k=5 | 48/56 | 4 | 0 | 0.125 | |
| **1000/200 k=3** | **44/56** | — | — | — | **production default** |

**Not one of the 11 configurations reaches even a nominal p < 0.05**, and two separate
reasons would still rule out the leaders if one had.

1. **Multiplicity.** The best of 11 configurations tried on the same questions is not a
   single pre-specified test. Bonferroni multiplies a nominal p by 11, so the grid's best
   result at p = 0.065 lands near 0.72. Reporting the maximum of a sweep as though it were
   planned in advance is the selection error this whole file exists to avoid.
2. **The one clean test fails.** `400/80 k=5` was chosen on `questions.jsonl` *before*
   these 32 existed, which makes the expanded file genuine held-out data for it. Scored on
   those 32 alone: 23/32 → 26/32, gained 4, lost 1, **p = 0.38**. The one comparison here
   with no selection problem does not come close.

So the defaults in `main.py` stay where they are, as the comment there says. The position
has improved though: the question is now *testable*, the leading candidate is identified,
and what it needs is more held-out questions rather than another sweep. Re-running the
sweep on a wider grid is the least useful thing anyone could do next.

### What *is* robust

Two findings survive the small sample, because they are large and directional:

- **MMR retrieval is actively harmful here** (17/24 against 21/24). Maximal marginal
  relevance optimises for diverse passages, and these questions need one specific page,
  so diversity trades away the only thing that matters.
- **Normalising the embeddings changes nothing at all** (21/24 either way), so the
  cosine-vs-L2 distinction is not what is limiting retrieval on this corpus.

## How `questions_expanded.jsonl` is built, and what to distrust in it

`build_expanded.py` reads the 722-pair pool from the sibling `insaaf-finetune-vs-rag`
repo, where each pair already carries the page it was generated from, a verbatim evidence
span, and a cosine similarity to the nearest original eval question. From 722 pairs it
keeps 32. The gates, in the order they fire, and what each one is for:

| Rejected | n | Why it would corrupt a score |
|---|---|---|
| `no_grounded_discriminating_key` | 463 | The answer carries no figure or citation that the evidence span also contains, so there is nothing checkable to key on |
| `too_close_to_original_eval` | 79 | Cosine ≥ 0.65 to an existing question: the two files must stay independent to be comparable |
| `key_kind_does_not_answer_the_question` | 37 | "Which officer may institute prosecution?" keyed on `Section 8`, which a correct answer naming the officer would fail |
| `deictic_no_antecedent` | 32 | "it"/"they" with nothing to refer to once the question is asked on its own |
| `meta_question` | 16 | Asks about the document's own layout ("Which act is mentioned in section 2.9?") rather than about labour law |
| `evidence_states_competing_figures` | 14 | The span states several amounts, so grounding no longer says *which* one answers the question |
| `key_already_in_the_question` | 8 | Scoring is `key in answer`, so a model echoing the question would score correct for free |
| `malformed_question` | 7 | Not a question, or under 25 characters |
| `answer_key_already_used` | 5 | Two questions accepting the same key cannot both be scored when only one gold page can be retrieved |

Three things to hold against this file:

- **The keys are machine-derived, not reviewed by a lawyer or by anyone else.** They are
  grounded in the verbatim evidence span, which is stronger than keying off the generator's
  prose, but it is not the same as being checked. Spot-check before quoting a number from
  this file in public.
- **Scoring is substring matching**, so a key must not be a prefix of another real citation.
  `Section 2` sits inside `Section 20` and `Section 2(21)`, so single-digit statute
  references are rejected outright; that is why the set skews to two-digit sections.
- **Coverage is skewed to pages that state figures and citations.** 12 statute references,
  7 amounts, 7 durations, 4 act names, 1 percentage, 1 count. Pages whose facts are prose
  are absent, and adding them mechanically was tried and abandoned: the extractor produced
  fragments like `Overlapping of` and `Pulp and` that would mark correct answers wrong.

## Three answer keys were wrong, and what that cost

A hand audit of all 32 generated keys on 31 Dec 2026 checked each one against its gold
page in the handbook PDF. Every key was present on the page it cited. Three were still
defective, in ways only reading them catches:

| id | Defect | Effect on the score |
|---|---|---|
| `e08` | Key was `5 hours`. The handbook says the total period of work inclusive of rest interval is **10.5 hours**; `5 hours` belongs to the neighbouring s.55 rest-interval sentence | Graded a **wrong answer as correct**. It did not change the published number only because the model happened to answer "10.5 hours", and `5 hours` is a substring of that |
| `e09` | Key was `14 years`; the model answered "has not completed his **14th year** of age", which is right and does not substring-match | **False negative** — the score was one too low |
| `e17` | *"Is the employer's contribution the same as the employee's?"* is a yes/no question keyed on `12%`, so a correct "yes, they are the same" would score wrong | Latent. The model answered with ESI rates and was wrong anyway, so it never bit |

`e08` and `e09` were fixed by correcting the keys. `e17` could not be: a yes/no question
has no good key under substring matching, so **the question itself was reworded** to ask
for the figure. That makes the expanded file as of 31 Dec a slightly different instrument
from the one `run_2026-12-30.json` was scored on, which is why both run files are kept.

Re-scoring the *same recorded answers* with the corrected keys moves the expanded file
from 21/32 to 22/32 — that is the isolated cost of the two key bugs. A fresh run with the
reworded `e17` gives 23/32, and pooled **43/56 accuracy, 44/56 hit@3** (was 41/56 and
43/56). `run_eval.py`'s own paired test calls the +2 `p = 0.5`, which is correct and worth
reading carefully: these are **scoring corrections, not a system improvement**, and
nothing about the retriever or the model changed between the two runs.

The general lesson is the one the build gates were written for and still missed. A key
can be present on the right page, of the right kind, and unique, and still not answer the
question that was asked. The gates in `build_expanded.py` are syntactic; this failure is
semantic, and 32 questions is small enough that reading them is cheap. Do that before
publishing any number from a generated set.

## Metrics, and one that used to mislead

`refused_despite_hit` and `refused_after_miss` are reported separately. An earlier
`false_refusals` counted both together, which overstated the generator's error rate
threefold: of the 3 refusals on 23 Oct 2026, only `q09` had its gold page retrieved and
refused anyway. The other two declined because retrieval genuinely missed the page,
which is the behaviour the prompt asks for.

`run_eval.py` also prints a paired McNemar comparison against the most recent previous
result file, with an explicit verdict line, so a run that moves the score by one or two
questions is reported as noise rather than progress.
