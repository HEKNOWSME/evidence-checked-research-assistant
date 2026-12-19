# Defence guide

A walkthrough of the code so you can explain every part, plus answers to questions the professor
is likely to ask. Read it with the code open.

## 1. The big picture in one minute

"I split answering a research question into four jobs: search, read, check, write. Each job is an
agent. They share one state object in LangGraph. The interesting part is the Verifier: it checks
every claim against the exact passage it cites, and if too many claims fail, it sends a new query
back to Search. At most twice, so the cost stays predictable. Then I measured whether this actually
helps, against a single-prompt baseline and with ablations."

## 2. Walk through one question

Run `python -m ra "How does QLoRA reduce memory use compared with LoRA?"` and follow along.

| Step | File | What to say |
|---|---|---|
| Memory check | `ra/graph.py` (`memory_node`) and `ra/memory.py` | Same or very similar question seen before (cosine of question embeddings at least 0.93)? Return the stored answer, zero API calls. |
| Search | `ra/agents/search.py` | The model gets a `search_arxiv` tool and decides the queries itself. That is the tool-calling part. I run the real search in code, with arXiv's 3 second rule. On a retry I skip the model and use the Verifier's suggested query. |
| arXiv client | `ra/tools/arxiv_client.py` | arXiv's ranking was weak (it did not return the LoRA paper for "LoRA low-rank adaptation"), so I fetch 4 times more results and re-rank by keyword matches in title and abstract. |
| Reader, part 1 | `ra/agents/reader.py`, `ra/tools/pdf.py` | Download PDFs (cached), cut the reference list, split into 180-word chunks with 40 words overlap. The abstract is always one chunk. |
| Hybrid search | `ra/retrieval/hybrid.py` | BM25 rank and embedding rank for every chunk, merged with Reciprocal Rank Fusion: score = 1/(60 + rank_bm25) + 1/(60 + rank_dense). Using ranks avoids comparing BM25 scores with cosine values, which live on different scales. |
| Compression | `ra/retrieval/compress.py` | For each passage keep at most 3 sentences close to the question, drop sentences almost identical to one already kept, stop at about 2,500 tokens. |
| Reader, part 2 | `ra/agents/reader.py` (`draft_claims`) | One model call turns the passages into up to 8 short claims, each citing passage ids like P3. Citations to passages that don't exist are dropped in code. |
| Verifier | `ra/agents/verifier.py` | One batched call labels every claim and copies the sentence that backs it. Then code checks that sentence really appears in the cited passage (fuzzy match, 85%). If not, the claim is downgraded. This is the deterministic part that the model can't fake. |
| Retry decision | `ra/agents/verifier.py` (`route_after_verify`) | More than 30% unsupported and fewer than 2 retries: go back to Search. |
| Writer | `ra/agents/writer.py` | Only supported and weak claims go in. The model writes the prose; code builds the reference list from the passages' paper ids, so a reference can't be invented. Unsupported claims are listed separately. |

## 3. Why these choices

- **Why multiple agents and not one big prompt?** Each step can be tested and measured on its own,
  and the Verifier gives a point where bad claims get stopped. The ablation "no verifier" shows what
  that step is worth.
- **Why a fixed pipeline with a retry, not a supervisor agent that decides everything?** A supervisor
  spends a model call on every decision, which the free tier can't afford, and it is harder to debug.
  The retry loop still makes it agentic: the system changes its own plan based on what it found.
- **Why LangGraph and not Google ADK?** LangGraph works with any provider; I needed both Gemini and
  Groq. ADK is built around Gemini.
- **Why Gemini and Groq both?** Gemini's terms say only paid services can be offered to users in the
  EEA. Poland is in the EEA. So the plan was Gemini privately and Groq for the public demo. Then Google
  refused the free tier for my project ("billing required"), and I moved the evaluation to Groq with
  one setting (`LLM_PROFILE`). Good story for the defence: the provider abstraction paid off the same day.
- **Why BM25 plus embeddings?** BM25 finds exact terms like "NF4". Embeddings find paraphrases.
  Together they miss less. The dense-only and BM25-only ablations measure this.
- **Why compression?** Groq allows about 8,000 tokens a minute per model. Without compression the
  evidence alone can blow that. The no-compression ablation shows the token cost.
- **Why a small local embedding model?** It costs nothing, runs on 8 GB of RAM, and keeps paper text
  off external embedding APIs.

## 4. Likely questions

**"How do you know the Verifier is right?"**
I don't fully trust it, which is why there is a code check on the quoted evidence, and why the
evaluation uses a separate judge plus a sample I labelled by hand. I report the agreement.

**"Isn't the judge biased toward its own answers?"**
That's why the judge runs on Qwen, a different model family from the GPT-OSS models that write the
answers. Each judged row also records which model actually judged it, in case Qwen was busy and a
fallback model was used. On top of that I hand-checked a sample and report the agreement rate.

**"What does the system do with a false premise?"**
Show a trap question in the app, for example "Why does QLoRA need eight GPUs to finetune a 65B model?"
The paper says one 48 GB GPU. The Verifier should mark the premise unsupported and the Writer should
say so.

**"The ablations reuse cached replies. Aren't their times unfairly fast?"**
No. The cache stores how long each original call took, and the evaluation adds that time back
when it replays a cached reply. So every system's seconds per question reflect real model time,
not a cache lookup.

**"Can the model invent a reference?"**
No. The reference list is built in code from the papers that were actually retrieved. The model only
writes bracket numbers, and the metric checks every bracket number points to a real reference.

**"What happens if the free quota runs out during the demo?"**
The app rotates to the next Groq model. If all are exhausted, it says so and the Saved examples tab
replays full recorded runs at no cost.

**"What would you do with more time?"**
GraphRAG over papers, methods and datasets; OpenAlex as a second source; a supervisor agent compared
against this fixed pipeline; a stronger, paid model as the judge.

## 5. Demo script (about 4 minutes)

1. Open the "How it works" tab and show the diagram (30 s).
2. Ask "How does QLoRA reduce memory use compared with LoRA?" Open each panel as it appears: queries,
   passages with BM25 and dense ranks, verdict table with quotes (2 min).
3. Ask a trap question and show the retry and the "Could not be verified" section (1 min).
4. Ask the first question again and show the "From memory" badge with zero API calls (30 s).

If the network fails, use the Saved examples tab: it replays complete runs.
