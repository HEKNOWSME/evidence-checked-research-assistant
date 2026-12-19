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
    OUT.mkdir(parents=True, exist_ok=True)
    diagram = ROOT / "docs" / "pipeline.png"
    pipeline(diagram)

    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(11)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.2)

    # ---------- title ----------
    para(doc, "Machine Learning, WSB 2026W", size=11, color=GREY)
    doc.add_heading("An Evidence-Checked Multi-Agent Research Assistant", 0)
    para(doc, f"{author}\nProject report, topic area: Agentic Workflows", size=12)
    para(doc, "Code: https://github.com/HEKNOWSME/evidence-checked-research-assistant", size=10, color=GREY)

    # ---------- abstract ----------
    doc.add_heading("Abstract", 1)
    para(doc, "Language models answer research questions fluently, but they also invent sources and state "
              "unsupported claims with confidence. I built a research assistant for machine learning papers in which "
              "four agents split the work: a Search agent picks arXiv queries through tool calling, a Reader agent "
              "ranks paper passages with hybrid search and compresses them, a Verifier agent checks every claim "
              "against the passage it cites, and a Writer agent answers from verified claims only. When too many "
              "claims fail the check, the Verifier sends a new query back to Search, at most twice. "
              f"I compared the system with a single-prompt baseline and with five ablations on {res.n_questions() or 30} "
              "questions, including trap questions with false premises. The whole project runs at zero cost on free "
              "API tiers.")
    if res.ready:
        bullets(doc, res.findings()[:3])

    # ---------- 1 introduction ----------
    doc.add_heading("1. Introduction", 1)
    para(doc, "When I ask a chatbot about a paper, I usually cannot tell whether the answer is grounded or made up. "
              "A wrong answer with a real-looking citation is worse than no answer, because it looks trustworthy. "
              "This project tries a simple idea: do not let one model do everything at once. Finding papers, "
              "reading them, checking claims and writing are separate steps, each done by its own agent, and the "
              "checking step can reject claims before the user sees them.")
    para(doc, "The question I test is: does an explicit verify-and-retry step make cited answers more faithful, "
              "and what does it cost in tokens and time?")

    # ---------- 2 background ----------
    doc.add_heading("2. Background", 1)
    bullets(doc, [
        "Retrieval-augmented generation (Lewis et al., 2020, arXiv:2005.11401) gives a model retrieved documents "
        "to ground its answer. My Reader and Writer follow this idea.",
        "ReAct (Yao et al., 2022, arXiv:2210.03629) lets a model alternate between reasoning and calling tools. "
        "My Search agent uses tool calling to decide what to search for.",
        "Chain-of-Verification (Dhuliawala et al., 2023, arXiv:2309.11495) shows that having a model check its "
        "own claims reduces hallucination. My Verifier applies this, and adds a check in code that the quoted "
        "evidence really exists.",
        "BM25 is a classic keyword ranking function, and Reciprocal Rank Fusion (Cormack et al., 2009) is a "
        "simple way to merge rankings from different methods without calibrating their scores.",
        "LangGraph is a library for building agent workflows as state graphs, which makes the retry loop a "
        "plain conditional edge.",
    ])

    # ---------- 3 design ----------
    doc.add_heading("3. System design", 1)
    figure(doc, diagram, "Figure 1. The agent pipeline. The dashed red edge is the retry loop.")
    table(doc, [
        ["Agent", "What it does", "LLM calls"],
        ["Search", "The model chooses 1 to 3 keyword queries by calling a search_arxiv tool. On a retry it reuses "
                   "the Verifier's suggested query without a model call.", "1 (0 on retry)"],
        ["Reader", "Downloads PDFs, splits them into chunks, ranks them with hybrid search, compresses the best "
                   "ones and writes up to 8 short claims, each citing passages.", "1"],
        ["Verifier", "Labels all claims as supported, weak or unsupported in one call and copies the backing "
                     "sentence. Code checks the quote occurs in the passage and downgrades the claim if not.", "1"],
        ["Writer", "Writes the answer from supported and weak claims. The reference list and the list of "
                   "unverified claims are built by code.", "1"],
    ], widths=[2.5, 11.5, 2.5])
    para(doc, f"A normal question costs four model calls; each retry adds two. The Verifier asks for a retry when "
              f"more than {SETTINGS.unsupported_threshold:.0%} of claims are unsupported, and at most "
              f"{SETTINGS.max_retries} retries are allowed.")

    doc.add_heading("3.1 Techniques from the course", 2)
    para(doc, "Hybrid search. ", size=None).runs[0].bold = True
    doc.paragraphs[-1].add_run("Each chunk gets a BM25 score and a cosine similarity from a small local embedding "
                               "model (bge-small, run on CPU). The two rankings are merged with Reciprocal Rank "
                               "Fusion, score = sum of 1 / (60 + rank). Keywords catch exact names like NF4; "
                               "embeddings catch paraphrases.")
    para(doc, "Context compression. ").runs[0].bold = True
    doc.paragraphs[-1].add_run(f"Only the sentences closest to the question are kept from each passage, "
                               f"near-duplicates are removed, and the evidence stops at about "
                               f"{SETTINGS.context_token_budget:,} tokens. This keeps prompts small enough for "
                               f"the free tier.")
    para(doc, "Persistent memory. ").runs[0].bold = True
    doc.paragraphs[-1].add_run("A SQLite file stores past answers, paper text, embeddings and search results. A "
                               "repeated question is answered with no API calls, and no paper is downloaded or "
                               "embedded twice.")

    doc.add_heading("3.2 The live agent trace", 2)
    para(doc, "The Streamlit app shows each agent's output as soon as it finishes: the queries and papers, the ranked "
              "passages with their BM25 and embedding ranks, the claims with their verdicts and quoted evidence, "
              "and the retry decision. This made debugging much easier, and it lets a user see why an answer says "
              "what it says.")

    # ---------- 4 implementation ----------
    doc.add_heading("4. Implementation and cost", 1)
    para(doc, "The code is Python with LangGraph, rank-bm25, fastembed, PyMuPDF and Streamlit. It ships with a "
              "Dockerfile so it runs the same on Windows, Mac and Linux, and with offline tests that use a fake "
              "model.")
    para(doc, "I combined two free model providers. Google's Gemini API terms say: \"You may use only Paid Services "
              "when making API Clients available to users in the European Economic Area, Switzerland, or the United "
              "Kingdom.\" Poland is in the EEA, so my plan was to use Gemini only privately, for development and "
              "evaluation, and to run the public demo on Groq. When I started the evaluation, Google refused the "
              "free tier for my project altogether (\"billing required\"). Because the provider sits behind one "
              "setting, I moved the evaluation to Groq the same day. A side benefit is that the evaluated system is "
              "exactly the one the public demo runs.")
    para(doc, "Groq's free limits are small: about 100 requests a day and 8,000 tokens a minute per model. The "
              "system rotates across three models (gpt-oss-120b, gpt-oss-20b and qwen3.8-27b), keeps reasoning "
              "effort low, waits out per-minute limits during the evaluation, and caches every reply so a stopped "
              f"run resumes for free. The app limits each visitor to {SETTINGS.session_cap} questions and answers "
              "repeats from memory.")

    # ---------- 5 evaluation ----------
    doc.add_heading("5. Evaluation setup", 1)
    para(doc, f"I wrote {res.n_questions() or 30} questions: factual ones, comparisons between methods, and trap "
              "questions with a false premise or no answer in the literature (for example, asking why QLoRA needs "
              "eight GPUs for a 65B model when the paper uses one). For most questions I listed the arXiv id of "
              "the paper that should be found.")
    table(doc, [
        ["System", "What changes"],
        ["Baseline", "One model call with the abstracts from a plain arXiv search"],
        ["Full system", "Everything switched on"],
        ["No verifier", "Search, Reader and Writer only"],
        ["Dense only / BM25 only", "One ranking method instead of hybrid"],
        ["No compression", "Full passages go to the Verifier and Writer"],
    ], widths=[4.5, 12])
    bullets(doc, [
        "Supported-claim rate: an LLM judge splits each answer into claims and checks each against the cited text. "
        "I hand-labelled a sample to check the judge.",
        "Citation validity: share of citations that point to papers the system actually retrieved (checked in code).",
        "Trap handling: share of trap questions where the answer points out the problem.",
        "Evidence precision: share of evidence passages that come from the expected papers.",
        "Cost: tokens and seconds per question. Ablations reuse cached model replies, so only the baseline and "
        "the full system have a fair latency.",
    ])

    # ---------- 6 results ----------
    doc.add_heading("6. Results", 1)
    if res.ready:
        table(doc, res.table(), widths=[3.6, 2.6, 2.6, 2.4, 2.8, 2.6])
        figure(doc, chart(res, "quality"), "Figure 2. Answer quality by system.")
        figure(doc, chart(res, "cost"), "Figure 3. Tokens and time per question.", width_cm=14)
        figure(doc, chart(res, "retrieval"), "Figure 4. Effect of the ranking method on evidence.", width_cm=11)
    bullets(doc, res.findings())

    # ---------- 7 discussion ----------
    doc.add_heading("7. Discussion and limitations", 1)
    bullets(doc, [
        "The Verifier can only say whether a claim matches the retrieved text. It cannot tell whether the paper "
        "itself is right, and arXiv preprints are not always peer reviewed.",
        "The judge is also a language model. It runs on a different model family (Qwen) from the one writing "
        "the answers (GPT-OSS) to reduce self-preference, but it can still be wrong; the hand-checked sample "
        "measures how often.",
        "arXiv's search ranking is weak for short queries, so the right paper is sometimes never retrieved. "
        "Better query planning or a second source such as OpenAlex would help.",
        "Thirty questions is a small test set, so differences of a few percentage points should not be over-read.",
        "Free-tier limits shaped the design: the batched verification call and the compression step exist "
        "partly because of them.",
    ])

    # ---------- 8 conclusion ----------
    doc.add_heading("8. Conclusion and future work", 1)
    para(doc, "Splitting the task between agents made each step visible and testable, and the verification step "
              "gave the system a way to refuse claims it could not support. The evaluation shows what this buys "
              "and what it costs. Next steps would be GraphRAG over papers, methods and datasets, OpenAlex as a "
              "second source, and a supervisor agent that chooses the next step itself, compared against this "
              "fixed pipeline.")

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
