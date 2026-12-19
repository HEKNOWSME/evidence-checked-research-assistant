# Project Proposal: An Evidence-Checked Multi-Agent Research Assistant

**Course:** Machine Learning (WSB, 2026W)
**Author:** _your name_
**Topic area:** Agentic Workflows
**Timeline:** 20 December 2026 to 2 January 2027
**Budget:** zero (free tiers and open-source tools only)

---

## 1. Summary

I am building a research assistant that answers questions about machine learning papers. Instead of
asking one language model and hoping for the best, the work is split between four agents:

1. a **Search** agent that decides what to look for on arXiv,
2. a **Reader** agent that finds the relevant passages and writes short claims citing them,
3. a **Verifier** agent that checks each claim against the passage it cites,
4. a **Writer** agent that writes the final answer from verified claims only.

If too many claims turn out to be unsupported, the Verifier sends a new query back to Search and the
loop runs again, at most twice. The app shows every step live, so you can watch the agents work and
see why a claim was accepted or thrown out.

The main question I want to answer is simple: **does adding a verification step actually make cited
answers more faithful, and what does it cost in time and tokens?** I test this against a
single-prompt baseline and with ablations that switch off one component at a time.

## 2. Why this problem

Language models are good at sounding confident about research. They also invent papers, attach a
claim to the wrong source, or present a shaky result as settled. For a student that is a real
problem, because a fluent wrong answer looks the same as a correct one.

Splitting the job into find, read, check and write makes each step visible and testable. It also gives
the system a point where it can catch an unsupported claim before the user ever sees it.

## 3. Goals

1. A working four-agent pipeline with a bounded retry loop.
2. Three techniques from the course list: hybrid search, context compression and persistent memory.
3. A Streamlit app with a live agent trace that anyone can open through a link, at no cost.
4. A proper evaluation: baseline, full system and ablations on a fixed question set.
5. Hand-ins: source code, written report, slides and a live demo.

## 4. Scope

In scope: English questions about ML/AI research, answered from arXiv papers. arXiv is open access,
so the Reader can use the full text and not only abstracts.

Out of scope: other fields, paywalled sources, and fine-tuning models. The Verifier also does not
"prove" facts. It labels claims as supported, weak or unsupported based on the retrieved text.

## 5. Design

### 5.1 Pipeline

```mermaid
graph LR
  Q[Question] --> M{Seen before?}
  M -->|yes, from memory| A[Answer]
  M -->|no| S[Search agent]
  S --> R[Reader agent]
  R --> V[Verifier agent]
  V -->|too many unsupported claims, max 2 retries| S
  V -->|verified| W[Writer agent]
  W --> A
```

The pipeline is a LangGraph state graph. All agents read and write one shared state: the question,
queries, papers, passages, claims, verdicts and a retry counter.

| Agent | What it does | LLM calls |
|---|---|---|
| Search | The model chooses 1 to 3 short keyword queries by calling a `search_arxiv` tool. On a retry it reuses the Verifier's suggested query instead | 1 (0 on retry) |
| Reader | Downloads PDFs, splits them into chunks, ranks chunks with hybrid search, compresses the best ones, then writes up to 8 claims that cite passages (P1, P2, ...) | 1 |
| Verifier | Labels all claims in one call and copies the exact sentence that backs each one. Code then checks that the quote really occurs in the cited passage, and downgrades the claim if it doesn't | 1 |
| Writer | Writes a 120 to 250 word answer from supported and weak claims. The reference list and the "could not be verified" section are added by code | 1 |

So a normal question costs 4 LLM calls, and each retry adds 2. That matters a lot on a free tier.

Retry rule: if more than 30% of claims are unsupported and fewer than 2 retries have happened, go
back to Search. After that the Writer answers with what is supported and says openly what is missing.

### 5.2 Course techniques

**Hybrid search.** Each chunk gets a BM25 keyword score and an embedding similarity score from a small
local model (bge-small, run on CPU with fastembed). The two rankings are merged with Reciprocal Rank
Fusion. Keywords catch exact names like "QLoRA" or "NF4". Embeddings catch paraphrases.

**Context compression.** Before the evidence goes to the Verifier and Writer, the Reader keeps only the
sentences of each passage that are close to the question, drops near-duplicates, and stops at a budget
of about 2,500 tokens. I measure the effect directly: tokens per question with and without it.

**Persistent memory.** One SQLite file stores past answers, downloaded paper text, embeddings and search
results. A repeated or near-identical question is answered from memory with zero API calls, and a paper
is never downloaded or embedded twice. The app shows a "from memory" badge when this happens.

**Optional extra if time allows:** GraphRAG over papers, methods and datasets. I left it out of the
core because it is the hardest part to explain and the heaviest on free-tier tokens.

### 5.3 The live agent trace

This is the main thing I want to show in the demo. While a question runs, the app adds one panel per
agent as it finishes:

- Search: the queries the model chose and the papers found
- Reader: chunks searched, passages kept, tokens before and after compression, and each passage's
  BM25 rank, embedding rank and fused score
- Verifier: a table of claims with their status, the quoted evidence and the reason
- Retry: when it happens, why (share of unsupported claims) and which new query is used
- Writer: the final answer, references and total tokens used

Runs can be saved and replayed in the app, so the demo still works if the free quota runs out.

### 5.4 Tools

| Part | Choice | Why |
|---|---|---|
| Language | Python | Everything needed has wheels for Python 3.12 and 3.14 |
| Orchestration | LangGraph | Works with any provider; the retry loop is just a conditional edge |
| LLM for development and evaluation | Google Gemini, free key (planned) | Used only by me. **Update:** Google refused the free tier for my project, so the evaluation runs on Groq |
| LLM for the shared demo | Groq, free key | No conflict with the Gemini EEA clause (see 5.5) |
| Papers | arXiv API | Free, no key, full text |
| PDF text | PyMuPDF | Fast and reliable |
| Retrieval | rank-bm25 and fastembed | Both run on a CPU with 8 GB of RAM |
| Memory | SQLite | Built into Python |
| App | Streamlit | One Python codebase, free hosting on Streamlit Community Cloud |
| Packaging | Docker and docker compose | Runs the same on Windows, Mac and Linux |

### 5.5 Staying at zero cost

**Gemini and Groq together.** I use both, each where it is allowed. Google's Gemini API terms (checked
on 19 December 2026) say: *"You may use only Paid Services when making API Clients available to users
in the European Economic Area, Switzerland, or the United Kingdom."* Poland is in the EEA, so a public
demo on the free Gemini tier would break that rule. Using Gemini myself for development and evaluation
is not making an app available to other users, so I use it there. The public demo runs on Groq.
Switching is one setting (`LLM_PROFILE=dev` or `demo`).

**Groq's free limits are tight.** Groq's rate-limit page lists 10 requests a minute, 100 requests a
day, 8,000 tokens a minute and 200,000 tokens a day for each of `openai/gpt-oss-120b`,
`openai/gpt-oss-20b` and `qwen/qwen3.8-27b`. To live with that, the app:
- rotates to the next model when one hits its limit,
- keeps reasoning effort low, because reasoning tokens count against the limit,
- compresses evidence so prompts stay small,
- limits each visitor to 5 questions and the whole app to about 40 a day,
- answers repeated questions from memory and shows saved runs when the quota is gone.

**Polite use of arXiv.** At least 3 seconds between API requests, as arXiv asks, and every paper is cached.

**Keys.** Stored in `.env` locally or as Streamlit secrets in the cloud. Never committed.

## 6. Evaluation

### 6.1 Questions

About 30 questions I write myself, on well-known ML topics I can judge:
- factual ("What problem does LoRA solve?"),
- comparative ("How does QLoRA differ from LoRA in memory use?"),
- trap questions with a false premise or no real answer in the literature, to see whether the system
  admits it doesn't know.

For many questions I also list the arXiv id of the paper that should be found, to measure retrieval.

### 6.2 Systems compared

| System | What changes |
|---|---|
| Baseline | One LLM call with the abstracts from a plain arXiv search |
| Full system | Everything on |
| No verifier | Search, Reader, Writer only |
| Dense only / BM25 only | One retrieval method instead of hybrid |
| No compression | Full passages go to the Verifier and Writer |

All of these run on Groq, the same provider as the public demo, so the evaluated system is exactly
the one people use. The judge uses a different model family (Qwen) from the one writing the answers
(GPT-OSS), so a model does not grade its own output.

### 6.3 Metrics

| Metric | How |
|---|---|
| Citation validity | Share of cited sources that exist and were really retrieved (checked by code) |
| Supported-claim rate | Share of claims in the answer backed by the cited text. An LLM judge scores all answers; I check a sample by hand and report how often we agree |
| Trap handling | Share of trap questions where the system flags the problem instead of inventing an answer |
| Retrieval recall | Share of expected papers that were found |
| Latency | Seconds per question |
| Cost | LLM calls and tokens per question |

What I expect: the full system beats the baseline on citation validity and supported claims, but is
slower and uses more tokens. The ablations show how much each part contributes. If a result comes out
mixed or negative, I report it as it is.

## 7. Timeline

| Dates | Work |
|---|---|
| 20 to 21 Dec | Repo, config, keys, Search agent and arXiv tool |
| 22 to 23 Dec | Reader: PDF text, chunking, hybrid search, compression |
| 24 to 26 Dec | Verifier and retry loop (lighter days over Christmas) |
| 27 Dec | Writer, end-to-end run from the command line |
| 28 Dec | Memory, usage limits, Streamlit app with live trace, Docker, deployment |
| 29 Dec | Question set and evaluation script |
| 30 Dec | Run baseline, full system and ablations, then the Groq check |
| 31 Dec to 1 Jan | Report and slides |
| 2 Jan | Rehearse the demo, record saved runs, fix last issues |

If time runs short, the minimum version is the four agents with retry, hybrid search and the app,
compared with the baseline only. I would drop GraphRAG first, then the compression ablation.

## 8. Risks

| Risk | What I do about it |
|---|---|
| Groq quota runs out during the demo | Memory, usage limits, model rotation and saved runs |
| Free terms or models change | Provider and model names live in one config file |
| The LLM judge is unreliable | I hand-check a sample and report agreement |
| Only 8 GB of RAM | Small CPU embedding model, a cap on papers per question, no local LLM |
| arXiv is slow | Requests spaced out, papers cached after the first download |
| `pip.exe` is blocked on my PC | `python -m pip` works; Docker is a second option |

## 9. Limitations and ethics

- The system can still be wrong. Every claim in the app shows its status and the quoted evidence, so
  the user can check it.
- arXiv papers are preprints and not always peer reviewed. The report and the app say so.
- The free Gemini tier lets Google use submitted content to improve its products, so I only send it
  research questions and public paper text, never personal data.
- The app collects no personal data. Questions are kept only in the local cache, for memory and limits.

## 10. Deliverables

1. Source code on GitHub with a README, `.env.example`, tests and a Dockerfile
2. A live Streamlit demo, plus saved runs as a fallback
3. A written report in Word
4. A PowerPoint presentation

## 11. Possible extensions

- GraphRAG over papers, methods and datasets
- OpenAlex as a second source, for citation counts
- A supervisor agent that picks the next step itself, compared with the fixed pipeline
