"""Build the written report as a Word file:  python -m docs.build_report [--author "Name"]

Text sections come from this file; every number and chart comes from the evaluation results.
Rebuild after each evaluation run. Output: docs/out/Report.docx"""
from __future__ import annotations

import argparse

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

from ra.config import ROOT, SETTINGS

from .figures import pipeline
from .results import Results, chart
from .sources import TRIAL_QUESTIONS, md_tables, trial_summary

OUT = ROOT / "docs" / "out"
GREY = RGBColor(0x66, 0x66, 0x66)


def para(doc, text: str, size: int | None = None, italic=False, color=None, align=None):
    p = doc.add_paragraph()
    run = p.add_run(text)
    if size:
        run.font.size = Pt(size)
    run.italic = italic
    if color:
        run.font.color.rgb = color
    if align is not None:
        p.alignment = align
    return p


def bullets(doc, items: list[str]):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def table(doc, rows: list[list[str]], widths: list[float] | None = None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            c = t.cell(i, j)
            c.text = cell
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
                    r.bold = i == 0
            if widths:
                c.width = Cm(widths[j])
    doc.add_paragraph()


def figure(doc, path, caption: str, width_cm: float = 16):
    if path and path.exists():
        doc.add_picture(str(path), width=Cm(width_cm))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(doc, caption, size=9, italic=True, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER)


def build(author: str) -> None:
    res = Results()
    risks = md_tables()
    trial = trial_summary()
    OUT.mkdir(parents=True, exist_ok=True)
    diagram = ROOT / "docs" / "pipeline.png"
    pipeline(diagram)
    n_q = res.n_questions() or 30

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)

    # ---------- title ----------
    para(doc, "Machine Learning, WSB 2026W", size=11, color=GREY)
    doc.add_heading("An Evidence-Checked Multi-Agent Research Assistant", 0)
    para(doc, f"{author}\nIndividual project · Research track · Method area: Agentic Workflows", size=12)
    para(doc, "Code: https://github.com/HEKNOWSME/evidence-checked-research-assistant", size=10, color=GREY)

    doc.add_heading("Abstract", 1)
    para(doc, "Language models answer research questions fluently, but they also invent sources and state "
              "unsupported claims with confidence. I built a research assistant for machine learning papers in which "
              "four agents split the work: a Search agent picks arXiv queries through tool calling, a Reader agent "
              "ranks paper passages with hybrid search and compresses them, a Verifier agent checks every claim "
              "against the passage it cites, and a Writer agent answers from verified claims only. When too many "
              "claims fail the check, the system searches again, at most twice. I compared it with a single-prompt "
              f"baseline and five ablations on {n_q} questions, including trap questions with false premises, and "
              "tried it with classmates. Everything runs at zero cost on free API tiers.")
    if res.ready:
        bullets(doc, res.findings()[:3])

    # ---------- 1 problem ----------
    doc.add_heading("1. Problem definition", 1)
    para(doc, "When I ask a chatbot about a paper, I usually cannot tell whether the answer is grounded or made up. "
              "A wrong answer with a real-looking citation is worse than no answer, because it looks trustworthy. "
              "Students are exactly the users who are least able to spot this.")
    para(doc, "The problem, stated precisely: given a question about machine learning research, produce a short "
              "answer in which every claim is backed by a passage from a real paper, show the user how the answer "
              "was built, and refuse or flag claims that cannot be backed up. Constraints: zero budget, a laptop "
              "with 8 GB of RAM, and free API tiers with tight limits.")

    # ---------- 2 market and literature ----------
    doc.add_heading("2. Market and literature analysis", 1)
    doc.add_heading("2.1 Existing tools", 2)
    para(doc, "Several products already answer questions from research papers. The descriptions below are general "
              "and based on their public positioning (checked December 2026):")
    table(doc, [
        ["Tool", "What it does", "Gap this project addresses"],
        ["Elicit", "AI research assistant that finds papers and extracts information into tables",
         "Paid tiers for heavy use; the checking of each claim is not shown step by step"],
        ["Consensus", "Search engine that answers questions from scientific papers",
         "Closed system; no view of how evidence was selected or rejected"],
        ["scite", "Shows whether later papers support or contrast a citation",
         "Checks citations between papers, not the claims in a generated answer"],
        ["Semantic Scholar", "Free academic search engine with short paper summaries",
         "Search and summaries only; does not compose or verify an answer"],
        ["General chat assistants", "Answer anything, sometimes with web citations",
         "Not specialised; citations can be wrong and are not checked against the quoted text"],
    ], widths=[3.2, 6.5, 6.8])
    para(doc, "Where this project fits: it is free and open source, it shows the full agent trace (queries, ranked "
              "passages, verdicts with exact quotes), and it checks in code that every quote really exists. It is a "
              "research prototype, not a competitor to these products.")
    doc.add_heading("2.2 Literature", 2)
    bullets(doc, [
        "Retrieval-augmented generation (Lewis et al., 2020, arXiv:2005.11401) grounds a model's answer in "
        "retrieved documents. The Reader and Writer follow this idea.",
        "ReAct (Yao et al., 2022, arXiv:2210.03629) lets a model alternate between reasoning and calling tools. "
        "The Search agent uses tool calling to decide what to search for.",
        "Chain-of-Verification (Dhuliawala et al., 2023, arXiv:2309.11495) shows that checking claims "
        "separately reduces hallucination. The Verifier applies this and adds a deterministic quote check.",
        "BM25 (Robertson and Zaragoza, 2009) and Reciprocal Rank Fusion (Cormack et al., 2009) are the basis of "
        "the hybrid search; bge-small (Xiao et al., 2023, arXiv:2309.07597) provides the embeddings.",
        "LangGraph models agent workflows as state graphs, which turns the retry loop into a conditional edge.",
    ])

    # ---------- 3 idea structuring ----------
    doc.add_heading("3. Idea structuring", 1)
    para(doc, "Track: research. Method from the course list: Agentic Workflows (multi-agent system with tool "
              "calling, planning and memory), using hybrid vector/keyword search and context compression.")
    para(doc, "Research question: does an explicit verify-and-retry step make cited answers more faithful, and "
              "what does it cost? I turned it into four testable hypotheses:")
    table(doc, [
        ["", "Hypothesis", "How it is tested"],
        ["H1", "The full system has a higher share of supported claims than a single prompt", "Full vs baseline"],
        ["H2", "The Verifier is what makes the difference, especially on trap questions", "Full vs no verifier"],
        ["H3", "Hybrid search puts more evidence from the right papers in front of the model", "Hybrid vs dense only vs BM25 only"],
        ["H4", "Compression cuts tokens without hurting answer quality", "Full vs no compression"],
    ], widths=[1.2, 9.5, 5.8])
    para(doc, "Design decisions, in order: split the task into find, read, check and write; keep a fixed pipeline "
              "with one bounded loop rather than a free supervisor agent (predictable cost on a free tier, easier "
              "to debug); never let the model write the reference list; show every step to the user.")

    # ---------- 4 technical details ----------
    doc.add_heading("4. Technical details", 1)
    figure(doc, diagram, "Figure 1. The agent pipeline. The dashed red edge is the retry loop.")
    table(doc, [
        ["Agent", "What it does", "LLM calls"],
        ["Search", "The model chooses 1 to 3 keyword queries by calling a search_arxiv tool. On a retry it uses the "
                   "Verifier's suggestion, or plans new keywords if that query was already tried.", "1 (0 or 1 on retry)"],
        ["Reader", "Downloads PDFs, splits them into chunks, ranks them with hybrid search, compresses the best "
                   "ones and writes up to 8 short claims, each citing passages.", "1"],
        ["Verifier", "Labels all claims as supported, weak or unsupported in one call and copies the backing "
                     "sentence. Code checks the quote occurs in the passage and downgrades the claim if not.", "1"],
        ["Writer", "Writes the answer from supported and weak claims. The reference list and the list of "
                   "unverified claims are built by code.", "1"],
    ], widths=[2.5, 11.5, 2.5])
    para(doc, f"The Verifier asks for a retry when more than {SETTINGS.unsupported_threshold:.0%} of claims are "
              f"unsupported, at most {SETTINGS.max_retries} times.")
    doc.add_heading("4.1 Techniques", 2)
    bullets(doc, [
        "Hybrid search: each chunk gets a BM25 rank and an embedding rank (bge-small on CPU); they are merged "
        "with Reciprocal Rank Fusion, score = sum of 1 / (60 + rank).",
        f"Context compression: only the sentences closest to the question are kept, near-duplicates are dropped, "
        f"and the evidence stops at about {SETTINGS.context_token_budget:,} tokens.",
        "Persistent memory: SQLite stores past answers, paper text, embeddings and search results; repeated "
        "questions cost no API calls.",
        "Live agent trace: the app streams each agent's actions and the model's reasoning while it works.",
    ])
    doc.add_heading("4.2 Models and cost", 2)
    para(doc, "Google's Gemini API terms say: \"You may use only Paid Services when making API Clients available "
              "to users in the European Economic Area, Switzerland, or the United Kingdom.\" Poland is in the EEA, "
              "so the public demo runs on Groq. My plan to use Gemini privately for the evaluation failed when "
              "Google refused the free tier for my project; one setting moved the evaluation to Groq too. Groq's "
              "free limits are small (about 100 requests a day and 8,000 tokens a minute per model), so the system "
              "rotates across gpt-oss-120b, gpt-oss-20b and qwen3.8-27b, keeps reasoning effort low, and caches "
              "every reply so a stopped evaluation resumes for free.")
    doc.add_heading("4.3 Engineering standards", 2)
    bullets(doc, [
        "Version control on GitHub with small, described commits.",
        "Automated tests (pytest) that run offline with a fake model, plus linting (ruff); both run on every "
        "push in GitHub Actions, which also builds the Docker image.",
        "Reproducible environment: pinned minimum versions, a Dockerfile and docker compose, so the app runs "
        "the same on Windows, Mac and Linux.",
        "Secrets only in environment variables (.env, git-ignored); a template file without keys is committed.",
        "Configuration in one place (ra/config.py and .env); prompts in one file (ra/prompts.py).",
        "Polite use of external APIs: arXiv requests spaced 3 seconds apart, all results cached.",
    ])

    # ---------- 5 risks ----------
    doc.add_heading("5. Risks foreseen and occurred", 1)
    para(doc, "I kept a risk log during the project (docs/RISKS.md). The most instructive event was a silent "
              "failure: Windows blocked the PDF library on my laptop, the Reader quietly fell back to abstracts, "
              "and the first evaluation run was invalid. The live agent trace made it visible.")
    if "Foreseen in the proposal" in risks:
        doc.add_heading("5.1 Foreseen", 2)
        table(doc, risks["Foreseen in the proposal"], widths=[4.2, 5.4, 6.9])
    if "Not foreseen, occurred" in risks:
        doc.add_heading("5.2 Not foreseen, occurred", 2)
        rows = [[r[1], r[2], r[3]] for r in risks["Not foreseen, occurred"]]
        table(doc, rows, widths=[5.5, 4.5, 6.5])

    # ---------- 6 results ----------
    doc.add_heading("6. Results", 1)
    doc.add_heading("6.1 Benchmark", 2)
    para(doc, f"{n_q} questions written by me: factual, comparative, and trap questions with a false premise or no "
              "answer in the literature. Systems: baseline (one call with abstracts), full system, and four "
              "ablations (no verifier, dense only, BM25 only, no compression). Metrics: supported-claim rate "
              "(LLM judge on Qwen, a different model family from the answer writer, checked against my own labels), "
              "citation validity (code), trap handling, evidence precision, tokens and seconds per question.")
    if res.ready:
        table(doc, res.table(), widths=[3.6, 2.6, 2.6, 2.4, 2.8, 2.6])
        figure(doc, chart(res, "quality"), "Figure 2. Answer quality by system.")
        figure(doc, chart(res, "cost"), "Figure 3. Tokens and time per question.", width_cm=14)
        figure(doc, chart(res, "retrieval"), "Figure 4. Effect of the ranking method on evidence.", width_cm=11)
    bullets(doc, res.findings())
    doc.add_heading("6.2 Realistic scenario: classmate trial", 2)
    if trial:
        para(doc, f"{trial['n']} classmates used the demo with their own questions and rated five statements "
                  "from 1 (disagree) to 5 (agree):")
        table(doc, [["Statement", "Average (1 to 5)"]] + [
            [TRIAL_QUESTIONS[k], "-" if v is None else f"{v:.1f}"] for k, v in trial["means"].items()],
            widths=[12, 4])
        if trial["comments"]:
            para(doc, "Selected comments:")
            bullets(doc, [f"\"{c}\"" for c in trial["comments"][:5]])
    else:
        para(doc, "Planned: 3 to 5 classmates use the demo with their own questions and rate it (see "
                  "eval/USER_TRIAL.md). Results will be added here.", italic=True, color=GREY)

    # ---------- 7 observations ----------
    doc.add_heading("7. Observations", 1)
    bullets(doc, [
        "The deterministic quote check catches what the model's own verdicts miss: claims labelled supported "
        "whose quoted evidence is not in the passage get downgraded, and this is visible in the trace.",
        "On trap questions the useful behaviour comes from the combination: the Reader writes what the papers "
        "actually say, the Verifier rejects the premise, and the Writer is told to say so in its first sentence.",
        "arXiv's search ranking is the weakest link. When the right paper is not retrieved, no amount of "
        "checking helps; the retry loop partly compensates by trying new keywords.",
        "Free-tier limits shaped the design: one batched verification call, compression, and caching all exist "
        "partly because of them.",
        "Silent fallbacks are dangerous: a missing PDF library looked like normal operation until the trace "
        "showed four chunks for four papers.",
        "Limitations: the Verifier checks claims against retrieved text, not whether the paper is right; arXiv "
        "preprints are not always peer reviewed; the judge is an LLM; the question set is small.",
    ])

    # ---------- 8 demo ----------
    doc.add_heading("8. Demo of the system", 1)
    para(doc, "The app is a chat. Each answer has a collapsible 'Agent steps' block above it that fills live while "
              "the agents work: queries, papers read, ranked passages, the model's reasoning, verdicts with exact "
              "quotes, and retries. Sources appear as cards under the answer; claims that could not be verified "
              "are listed separately. Saved runs can be replayed at no cost if the free quota is used up.")
    shot = ROOT / "docs" / "screenshot_trace.png"
    figure(doc, shot if shot.exists() else None, "Figure 5. The chat with the agent steps open.", width_cm=15)
    para(doc, "Run it: docker compose up (then open http://localhost:8501), or the hosted demo link in the README.")

    # ---------- 9 contribution ----------
    doc.add_heading("9. Contribution and use of AI tools", 1)
    para(doc, f"This is an individual project: {author} defined the problem, made the design decisions, ran the "
              "evaluation and the classmate trial, and wrote this report.")
    para(doc, "Use of AI tools: an AI coding assistant was used to help write and debug code and to draft "
              "documentation. All design choices, results and text were reviewed by me. "
              "[Check your course's rules on AI use and adjust this paragraph to match what you actually did.]",
         color=GREY)

    # ---------- 10 conclusion ----------
    doc.add_heading("10. Conclusion and future work", 1)
    para(doc, "Splitting the task between agents made each step visible and testable, and the verification step "
              "gave the system a way to refuse claims it could not support. The evaluation shows what this buys "
              "and what it costs. Next steps: GraphRAG over papers, methods and datasets; OpenAlex as a second "
              "source; and a supervisor agent compared against this fixed pipeline.")

    doc.add_heading("References", 1)
    for ref in [
        "Cormack, G. V., Clarke, C. L. A., Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and "
        "individual rank learning methods. SIGIR.",
        "Dhuliawala, S. et al. (2023). Chain-of-Verification Reduces Hallucination in Large Language Models. "
        "arXiv:2309.11495.",
        "Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. arXiv:2005.11401.",
        "Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. Foundations "
        "and Trends in Information Retrieval.",
        "Xiao, S. et al. (2023). C-Pack: Packaged Resources To Advance General Chinese Embedding (bge models). "
        "arXiv:2309.07597.",
        "Yao, S. et al. (2022). ReAct: Synergizing Reasoning and Acting in Language Models. arXiv:2210.03629.",
    ]:
        doc.add_paragraph(ref, style="List Number")

    path = OUT / "Report.docx"
    doc.save(path)
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="Your Name")
    build(ap.parse_args().author)
