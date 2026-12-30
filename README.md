<div align="center">

<img src="bot.png" alt="Insaaf Insight logo" width="120">

# Insaaf Insight

**A retrieval-augmented (RAG) legal assistant that answers questions about Indian labour law from a 96-page handbook, and shows the pages each answer came from.**

[![Live demo](https://img.shields.io/badge/Live_demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://insaaf-insight.streamlit.app/)
![Open-weight LLMs](https://img.shields.io/badge/Open--weight_LLMs-Groq_or_Ollama-0467DF?style=for-the-badge)
![LangChain](https://img.shields.io/badge/LangChain-FAISS-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)

</div>

## Example

> **Q:** What is the maximum number of working hours per week for an adult worker in a factory?
>
> **A:** An adult worker in a factory cannot be employed for more than 48 hours in a week (Section 51).
>
> *Sources: handbook page 14*

> **Q:** What is the minimum wage in Karnataka in 2026?
>
> **A:** I couldn't find the answer in the handbook. The passages provided do not mention the minimum wage in Karnataka in 2026.

Real outputs from Llama 3 via Ollama at temperature 0. The first matches page 14 of the handbook. The second shows it declining a question the handbook can't answer, instead of guessing.

## Contents

1. [How it works](#1-how-it-works)
2. [Run it](#2-run-it)
3. [Deploying the demo](#3-deploying-the-demo)
4. [Evaluation](#4-evaluation)
5. [Limitations](#5-limitations)
6. [The 2024 project team](#6-the-2024-project-team)
7. [The 2026 continuation](#7-the-2026-continuation)
8. [Source document](#8-source-document)

## 1. How it works

[![Architecture diagram of ishaan-bhalla/insaaf-insight-labour-laws-handbook](https://gitdiagram.com/ishaan-bhalla/insaaf-insight-labour-laws-handbook/diagram.png)](https://gitdiagram.com/ishaan-bhalla/insaaf-insight-labour-laws-handbook?utm_source=readme&utm_medium=picture)

*Architecture diagram (GitDiagram; click to explore it interactively).*

- **Retrieval:** LangChain's `PyPDFLoader` and `RecursiveCharacterTextSplitter`, Hugging Face sentence embeddings, and a FAISS similarity search. The index is built once per process. Chunk size, overlap, top-k and the embedding model are set by `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` and `EMBED_MODEL`, so a configuration can be evaluated without editing code.
- **Generation:** an open-weight model on **Groq** when `GROQ_API_KEY` is set (as on the hosted demo; the app picks a chat model Groq currently serves, preferring Llama, then gpt-oss), or Llama 3 on a local **Ollama** server otherwise. Both run at temperature 0.
- **Grounding:** the prompt passes each passage with its page number. The app lists the pages behind every answer, so it can be checked against the handbook.
- **Fallback:** on Groq a second model takes over if the first errors or stays rate-limited after 3 retries (60 s timeout per call). If both fail, the app says the model is busy instead of showing a raw error.

## 2. Run it

Tested with Python 3.12.

```bash
git clone https://github.com/ishaan-bhalla/Insaaf-Insight-Labour-Laws-Handbook.git
cd Insaaf-Insight-Labour-Laws-Handbook
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Then pick a model:

- **Fully local (free, no API keys):** install [Ollama](https://ollama.com/download) and run `ollama pull llama3`.
- **Hosted Llama 3 (free tier):** create a key at [console.groq.com](https://console.groq.com) and put `GROQ_API_KEY=...` in a `.env` file.

```bash
python main.py           # answers one example question in the terminal
streamlit run app.py     # the chat app
```

Optional settings: `GROQ_MODEL` (by default the app picks a chat model Groq currently serves), `OLLAMA_MODEL` (default `llama3`), and `LANGCHAIN_API_KEY` to turn on LangSmith tracing.

## 3. Deploying the demo

Streamlit Community Cloud can't run Ollama, so the hosted app uses Groq. In the app's **Settings → Secrets**, add:

```toml
GROQ_API_KEY = "gsk_..."
```

## 4. Evaluation

`eval/questions.jsonl` holds 24 factual questions spread across the handbook (pages 6-89), each with its gold page(s), a verbatim supporting snippet and short answer keys, plus 6 questions the handbook doesn't cover (UK redundancy pay, the US minimum wage, Indian tax slabs and others). `python eval/run_eval.py` scores the app on them.

`eval/questions_expanded.jsonl` adds 32 more fact questions on 32 pages the original set never reached, bringing the pooled total to 56. They're built by `eval/build_expanded.py` from a filtered pool of generated pairs, so each gold page is correct by construction. The original file stays the default, because every number in the table below was measured on it.

Run on 23 Oct 2026 with `openai/gpt-oss-20b` on Groq's free tier, top 3 chunks:

| Metric | Result |
|---|---|
| Retrieval: a gold page among the 3 retrieved | **21/24** |
| Answer contains the right fact | **19/24** (18/21 when retrieval found the page), 95% CI [0.60, 0.91] |
| Out-of-scope questions declined | **6/6** |
| Answers citing a page that wasn't retrieved | **0/24** |
| Refused despite retrieving the page | 1/24 (`q09`) |
| Refused after retrieval missed the page | 2/24 (correct behaviour) |
| LLM time per answer (median / 95th pct) | 6.7 s / 10.7 s |
| Retrieval time (median) | 55 ms |
| Tokens per answer (average in / out) | 816 / 172 |
| Cost | $0 (Groq free tier) |

The misses are worth reading: two answers used outside knowledge rather than the passages (60 weekly hours including overtime, where the handbook says 48; a 10% provident fund rate the handbook says rose to 12% in 1997), and three were refusals. Only one of those three is a generator fault: `q09` had its gold page retrieved and declined anyway, while the other two declined because retrieval genuinely missed the page, which is what the prompt asks for. The first answers took 0.6-1.1 s; the median is higher because the free tier throttled later calls. Results are in `eval/results/`. Answer keys are matched as text, so a correct answer in unusual wording would count as a miss.

**Treat every figure above as wide.** On 24 questions the 95% interval around 19/24 runs from 0.60 to 0.91, and a paired McNemar test needs 6 questions to change direction before any difference clears p < 0.05. [`eval/README.md`](eval/README.md) works through what that rules out, the main casualty being retrieval tuning: on this file the baseline fails only 3 questions, so fixing all of them caps out at p = 0.25.

Pooling the expanded file fixes the power problem and settles one worry along the way. Those questions were generated *from* the pages they test, so they might have shared page vocabulary and flattered retrieval; measured, they are the **harder** half (hit@3 22/32, against the hand-written set's 21/24). Together the two files give 56 fact questions with 13 baseline failures instead of 3, so a retrieval change is finally testable. Tested, the leading candidate still does not clear the bar: `400/80 k=5` was picked on the original 24, and on the 32 held-out questions it gains 5 and loses 1, **p = 0.22**. The two configs that do reach a nominal p < 0.05 on the pooled set are the best of 11 tried, which Bonferroni puts back at p ≈ 0.43. **The retrieval defaults are therefore unchanged**, and the next step is more held-out questions, not another sweep.

## 5. Limitations

- **One document.** It only knows this handbook, which predates India's 2019-2020 labour codes (the file dates from 2014, and the latest year it mentions is 2006). It can't speak to later law, other statutes or case law.
- **Small eval set, quantifiably so.** 30 hand-written questions plus 32 generated ones, 56 fact questions in all (a script checks every supporting snippet appears on its gold page). Six questions must flip before a paired test reaches p < 0.05; the expansion took the baseline's failures from 3 to 13, so that is now reachable, but the leading retrieval candidate still comes in at p = 0.22 on held-out questions. The generated half also skews to pages stating a figure or a citation, because no reliable answer key can be machine-derived from a prose answer, so pages of pure prose remain untested.
- **Retrieval can miss.** Only the 3 most similar chunks are used. A question phrased differently from the handbook may retrieve the wrong passages, and the answer is only as good as those passages.
- **Page citations come from retrieval, not the model.** The listed pages are what was retrieved; the model can still misread them.
- **Not legal advice.** It's an information tool.

## 6. The 2024 project team

B.Tech final-year project (Group 88), Department of CSE & IT, The NorthCap University, supervised by Dr. Nitin Malik (May 2024). Responsibilities as recorded in the project report (Chapter 13):

| Task | Responsible |
|---|---|
| Project planning and research | Ishaan, Priyanshu & Mukul |
| Environment setup | Priyanshu |
| Data collection and preprocessing | Ishaan & Mukul |
| Model selection and training | Priyanshu & Ishaan |
| Model evaluation and optimisation | Ishaan & Mukul |
| UI development | Mukul |
| Front end | Mukul & Ishaan |
| Back end | Priyanshu |
| Testing | Mukul |
| Documentation | Ishaan |

Team: **Ishaan Bhalla**, **Priyanshu Mishra** and **Mukul**.

Everything in section 7 below postdates that project and is not part of it.

## 7. The 2026 continuation

Solo work by **Ishaan Bhalla**, from October 2026 onward, on top of the 2024 project above.
It is listed separately because none of it was part of the group submission.

| Change | What it does |
|---|---|
| Groq / Ollama backends | Runs on Groq's free tier for the hosted demo, or a fully local Ollama server, picking a chat model Groq currently serves rather than a hard-coded name that gets retired |
| Model fallback | A second model takes over if the first errors or stays rate-limited after 3 retries, and the app reports a busy model instead of a raw traceback |
| Page citations | Every answer lists the handbook pages it was drawn from, and sources are suppressed when the handbook could not answer |
| Evaluation harness | `eval/run_eval.py` and the 30-question set in `eval/questions.jsonl`, scoring retrieval hit@k, answer accuracy, refusals and latency |
| Retrieval sweep | `eval/sweep_retrieval.py`, which scores chunking and top-k settings with no LLM, no API key and no GPU |
| Statistical reporting | Wilson confidence intervals and a paired McNemar test against the previous run, so a one or two question move is labelled as noise rather than progress |
| Refusal metric fix | Split `refused_despite_hit` from `refused_after_miss`; the combined figure had overstated the generator's error rate threefold |
| Expanded eval set | `eval/build_expanded.py` and the 32 questions in `eval/questions_expanded.jsonl`, taking the pooled set to 56 fact questions and lifting the baseline's failures from 3 to 13 |

Three findings from that work are written up in [`eval/README.md`](eval/README.md):

- **The original eval set could not validate a retrieval improvement.** It fails 3 of 24
  fact questions, and McNemar needs 6 one-directional flips to reach p < 0.05, so fixing
  every known failure still only reaches p = 0.25 — which is why the defaults were left
  alone despite a sweep finding a 24/24 configuration.
- **Expanding it lifted the ceiling but did not vindicate the candidate.** 56 pooled
  questions, 13 baseline failures, so the test is now possible. `400/80 k=5` — chosen on
  the original 24, and therefore cleanly testable on the 32 that came later — gains 5 and
  loses 1 on them, **p = 0.22**. Two configs do reach a nominal p < 0.05 on the pooled
  set, but they are the best of 11 tried and Bonferroni returns them to p ≈ 0.43. The
  defaults are still unchanged, now for a measured reason rather than a structural one.
  Worth noting against the obvious objection: the generated questions are the *harder*
  half (hit@3 22/32 vs 21/24), so they are not inflating anything.
- **A dependency bump moves the headline number by itself.** `pypdf` 6.2.0 and 7.4.2
  extract this PDF differently, which alone shifts hit@3 between 21/24 and 22/24 with no
  code change at all.

A separate repository, [insaaf-finetune-vs-rag](https://github.com/ishaan-bhalla/insaaf-finetune-vs-rag),
uses this handbook to test whether fine-tuning can substitute for retrieval. It is also
solo work and is kept apart from this project deliberately.

## 8. Source document

The knowledge base is *A Handbook on Labour Laws of India* by **Rajkumar S. Adukia** (B.Com (Hons.), LL.B, AICWA, FCA). All credit for its content belongs to the author; it is included here only so the project runs out of the box.
