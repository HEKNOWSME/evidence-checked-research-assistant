# Evidence-Checked Research Assistant

[![CI](https://github.com/HEKNOWSME/evidence-checked-research-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/HEKNOWSME/evidence-checked-research-assistant/actions/workflows/ci.yml)

A multi-agent system that answers questions about machine learning research using arXiv papers.
Four agents work in a pipeline: one searches, one reads, one checks every claim against the paper
text, and one writes the final answer with citations. If too many claims can't be backed up, the
checker sends the question back for another search round (at most twice).

Built for the Machine Learning course (WSB, 2026W), topic: Agentic Workflows. It costs nothing to run.

![pipeline](docs/pipeline.png)

## How it works

| Agent | What it does | LLM calls |
|---|---|---|
| Search | Lets the model pick 1 to 3 arXiv keyword queries through tool calling, then runs them | 1 |
| Reader | Downloads the PDFs, ranks chunks with hybrid search (BM25 + embeddings, merged with Reciprocal Rank Fusion), compresses them to the relevant sentences, writes short claims that cite passages | 1 |
| Verifier | Labels each claim supported, weak or unsupported and quotes the evidence. Code then checks the quote really appears in the passage | 1 |
| Writer | Writes the answer from verified claims only. The reference list is built by code, so sources can't be made up | 1 |

A SQLite file keeps past answers, downloaded papers and embeddings, so repeated work is free.

## Which model provider, and why two

| Profile | Provider | Used for |
|---|---|---|
| `dev` | Google Gemini (free key) | Optional, for private development only |
| `demo` | Groq (free key) | The shared app that other people open |

Google's Gemini API terms say only paid services may be used when an app is made available to
users in the EEA, Switzerland or the UK. Poland is in the EEA, so the public demo runs on Groq.
Using Gemini privately for development is not covered by that sentence. In the end Google refused the
free tier for my project ("billing required"), so the evaluation runs on Groq too. Gemini support
stays in the code: one setting switches it on.

Groq's free limits are small (about 100 requests a day and 8K tokens a minute per model), so the
demo rotates across three models, keeps prompts short with compression, and limits each visitor to
5 questions.

## Run it

You need free keys from [Google AI Studio](https://aistudio.google.com/apikey) and/or
[Groq](https://console.groq.com/keys).

```bash
cp .env.example .env      # then paste your keys into .env
```

### With Docker (same on Mac, Linux and Windows)

```bash
docker compose up --build
```

Open http://localhost:8501. The image already contains the embedding model.

### Without Docker

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt   # or requirements.txt for just the app
streamlit run app.py
```

Command line, with the full trace saved for the app's "Saved examples" tab:

```bash
python -m ra "How does QLoRA reduce memory use compared with LoRA?" --save examples/saved_runs/qlora.json
```

### Evaluation, report and slides

```bash
python -m eval.run_eval --limit 3          # quick check first
python -m eval.run_eval                    # all 30 questions, 6 systems (resumable, cached)
python -m eval.metrics                     # tables + charts in eval/results/dev/
python -m docs.build_report --author "Your Name"   # docs/out/Report.docx
python -m docs.build_slides --author "Your Name"   # docs/out/Slides.pptx
```

The full evaluation needs several hundred Groq calls. If the free daily limit stops it, run the
same command the next day and it continues where it stopped. `docs/DEFENCE_GUIDE.md` explains the
code step by step.

### Tests

```bash
python -m pytest
```

The tests use a fake LLM and fake arXiv responses, so they run offline and cost nothing.

## Project layout

```
ra/            the agents, graph, retrieval and memory
  agents/      search.py, reader.py, verifier.py, writer.py
  retrieval/   hybrid.py (BM25 + dense + RRF), compress.py, embedder.py
  tools/       arxiv_client.py, pdf.py
  graph.py     the LangGraph pipeline with the retry loop
  llm.py       Gemini / Groq switch
app.py         Streamlit app with the live agent trace
eval/          evaluation: questions, runner, metrics
tests/         offline tests
docs/          report and slide generators
```

## Limitations

The checker can only say whether a claim matches the retrieved text. It can't prove the paper
itself is right, and arXiv preprints are not always peer reviewed. The app shows every claim's
status and the quoted evidence so you can check it yourself.
