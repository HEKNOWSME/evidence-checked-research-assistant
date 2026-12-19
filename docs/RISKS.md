# Risk log

Risks I planned for in the proposal, and what actually happened while building the project.
Kept up to date during the project; the report's risk section is based on it.

## Foreseen in the proposal

| Risk | Plan | What happened |
|---|---|---|
| Groq free quota runs out (about 100 requests a day, 8K tokens a minute per model) | Rotate across 3 models, compress evidence, 5 questions per visitor, memory, saved runs as fallback | Per-minute limits were hit constantly during the evaluation. The client now waits them out and stops cleanly when the daily quota is gone, then resumes the next day |
| Free-tier terms or models change | Provider and model names in one config file | **Occurred**, see "Gemini refused" below. The one-setting switch worked as intended |
| The LLM judge is unreliable or biased | Hand-check a sample | Strengthened: the judge runs on a different model family (Qwen) than the answer writer (GPT-OSS), with an optional second judge from another provider (Gemini) |
| Only 8 GB of RAM | Small CPU embedding model, no local LLM | No problems so far; embedding ~150 chunks takes 10 to 40 s on this laptop |
| arXiv is slow or ranks badly | Cache everything, space requests 3 s apart | **Occurred**: arXiv did not return the LoRA paper for "LoRA low-rank adaptation". Fixed by fetching 4x more results and re-ranking by title/abstract keyword matches |
| `pip.exe` blocked on my PC | Use `python -m pip` | **Occurred** as expected; `python -m pip` works |

## Not foreseen, occurred

| Date | What happened | Impact | Response |
|---|---|---|---|
| 19 Dec | **Gemini free tier refused** for my Google project (403, "billing required") | The plan to run the evaluation on Gemini was impossible without paying | Moved the evaluation to Groq with one setting. Side benefit: the evaluated system is exactly the public demo |
| 19 Dec | **PyMuPDF's DLL blocked** by Windows Application Control on my PC. The Reader silently fell back to abstracts and stored them as if they were full papers | The first ~46 evaluation runs were invalid (the Reader had only abstracts). Found because the new live trace showed "ranking 4 chunks" for 4 papers | Pure-Python PDF fallback (pypdf), never cache an abstract as full text, purged the cache, threw away and reran the evaluation. Lesson: silent fallbacks hide failures, so the trace now says "abstract only" when it happens |
| 19 Dec | Retries repeated the **same query** when the Verifier had no new suggestion | Wasted model calls and quota | Search now plans new keywords and is told which queries already failed |
| 19 Dec | **Network timeouts** to Groq crashed the evaluation | Run stopped mid-way | Timeouts and 5xx errors are treated like rate limits: wait and retry |
| 19 Dec | **Broken Unicode** (unpaired surrogates from maths symbols) in pypdf output crashed SQLite | Run stopped | Clean the text when it is extracted; regression test added |
| 19 Dec | Cached LLM replies made **latency numbers meaningless** (0.0 s) | Timing results would have been wrong | Each cached reply stores how long the original call took; replays add that time back |
| 19 Dec | An **API key was pasted into a file tracked by git** (`.env.example`) | Would have been published with the next commit | Caught before committing; moved to `.env` (git-ignored); recommended creating a fresh key before deployment |
| 19 Dec | Docker build cache error ("parent snapshot does not exist") | Build failed once | Retried; a Docker Desktop cache glitch, not a project problem |

## Still open

- Groq's free limits during the live demo on the presentation day: saved runs are the fallback.
- Streamlit Community Cloud storage is temporary, so the memory database resets when the app restarts.
