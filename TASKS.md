# Project tasks and status

Deadline: **2 January 2027** (hand in report, slides, source code; give a live demo).
Last updated: 19 December 2026.

Tick a box when a task is done, and update "Where we left off" at the end of every session.

## Where we left off

- The full evaluation was **restarted from scratch** on 19 Dec after two bugs were fixed (see below).
  It runs on Groq and stops by itself when the free daily quota runs out; run the same command
  again the next day and it continues from where it stopped. Results go to `eval/results/demo/`.
  Not committed yet.
- Bugs found on 19 Dec: (1) Windows Application Control blocked PyMuPDF, so the Reader silently
  used abstracts for every paper. Fixed with a pypdf fallback, and the abstract fallback is no
  longer cached. (2) Cached LLM replies counted as 0 seconds. The cache now stores the real time.
  Both are in `docs/RISKS.md` as "not foreseen, occurred".
- The UI is now a chat with a live activity feed and the model's thinking, per agent.
- The report and slides follow the course's required sections. Research track, individual project.
- CI (ruff + pytest + docker build) runs on GitHub Actions.
- Everything except `eval/results/` is committed and pushed (private repo: github.com/HEKNOWSME/evidence-checked-research-assistant).

## Done

- [x] Proposal (`PROPOSAL.md`)
- [x] Four agents, LangGraph pipeline with retry loop, hybrid search, compression, SQLite memory
- [x] Streamlit app with live agent trace, usage caps, saved examples, "How it works" tab
- [x] Docker image (377 MB), tested on Linux inside the container
- [x] Offline tests (24 passing), ruff lint, GitHub Actions CI
- [x] Evaluation harness, 30 questions, LLM judge (Qwen), metrics and charts
- [x] Report (Word) and slides (PowerPoint) generators, defence guide
- [x] Saved demo run: trap question about QLoRA and eight GPUs (full text)
- [x] Chat UI with live agent steps and thinking (like a chat assistant's activity view)
- [x] Report and slides restructured to the required sections; `docs/RISKS.md`
- [x] Classmate trial kit: `eval/USER_TRIAL.md` and `eval/user_trial.csv`
- [x] Gemini free tier refused for this Google project (403, billing required): evaluation moved to Groq

## To do

### 1. Finish the evaluation (19 to 21 Dec)
- [ ] Let the full run finish. If it stopped on the daily quota, run again:
      `.venv\Scripts\python -m eval.run_eval`
- [ ] Build tables and charts: `.venv\Scripts\python -m eval.metrics`
- [ ] **You:** open `eval/results/demo/human_check.csv`, write 1 (supported) or 0 (not) in the
      `my_label` column for each claim, save, then run `python -m eval.metrics` again to get the
      judge agreement number
- [ ] **If a working Google key is added to `.env`:** add Gemini as a second, independent judge
      (another provider, so the strongest answer to "the judge is biased"). Answers stay on Groq.
      1. `python -m ra.check_models --test` (a real call; listing models is not enough, it worked
         even when the free tier was refused)
      2. `python -m eval.run_eval --judge-profile dev --judge-only` (writes `judged_dev.jsonl`)
      3. `python -m eval.metrics` (adds the Gemini columns and judge agreement to the summary,
         and the report picks them up automatically)
- [ ] Look at the numbers together and check they make sense (any surprises, any bugs?)
- [ ] Commit `eval/results/`

### 2. Demo material (21 to 22 Dec)
- [ ] Record 3 more saved runs for the Saved examples tab: QLoRA vs LoRA (the old one was
      abstract-only and was deleted), a comparison question, a question answered from memory.
      `python -m ra "question" --profile demo --save examples/saved_runs/name.json`
- [x] Screenshot of the live trace in the app, saved as `docs/screenshot_trace.png`
      (taken on the dev profile, so the sidebar says Gemini; retake on demo before the final build)
- [ ] **You:** run the classmate trial (3 to 5 people), steps in `eval/USER_TRIAL.md`, fill
      `eval/user_trial.csv`; the report picks it up

### 3. Put the demo online (22 to 23 Dec)
- [ ] **You decide:** make the GitHub repo public, or keep it private
      (Streamlit Community Cloud can deploy private repos once you connect GitHub)
- [ ] Deploy on Streamlit Community Cloud. Secrets to set there: `GROQ_API_KEY`, `LLM_PROFILE = "demo"`
- [ ] Test the public link: ask a question, check the 5-question cap and the saved examples
- [ ] Put the demo link in `README.md`, the report and the last slide
- [ ] **Recommended:** create a fresh Groq key (the current one was pasted into a tracked file once,
      never committed) and use the new one for the deployment

### 4. Your review (any time before 28 Dec)
- [ ] Check the expected arXiv ids in `eval/questions.jsonl`
- [ ] Read `docs/DEFENCE_GUIDE.md` with the code open
- [ ] Add your name: pass `--author "Your Name"` when building the documents, and fill the
      Author line in `PROPOSAL.md`

### 5. Report and slides (28 to 31 Dec)
- [ ] `python -m docs.build_report --author "Your Name"` and `python -m docs.build_slides --author "Your Name"`
      (output in `docs/out/`)
- [ ] Read both, adjust wording to your own voice, write the discussion section in your own words
- [ ] Check every slide visually (no text running off the slide)

### 6. Rehearse (1 to 2 Jan)
- [ ] Run the 4-minute demo script from `docs/DEFENCE_GUIDE.md` twice
- [ ] Backup plan if the network or quota fails: the Saved examples tab
- [ ] Hand in

### Optional, only if time is left
- [ ] GraphRAG over papers, methods and datasets
- [ ] OpenAlex as a second paper source

## Things to remember

- API keys live only in `.env` (ignored by git). Never put them in `.env.example`.
- Groq free limits: about 100 requests a day and 8K tokens a minute per model; the evaluation
  uses the same quota as the demo, so don't run big evaluations on demo day.
- Streamlit Community Cloud storage is temporary: the memory database resets when the app restarts.
  That's fine; the saved runs are in the repo.
- Commit messages: no Co-Authored-By line. Writing: no long dashes, keep it sounding like you.
