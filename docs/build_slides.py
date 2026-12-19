"""Build the presentation:  python -m docs.build_slides [--author "Name"]
Output: docs/out/Slides.pptx (16:9). Numbers and charts come from the evaluation results.
Put a screenshot of the app at docs/screenshot_trace.png and it is added to the Demo slide."""
from __future__ import annotations

import argparse

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

from ra.config import ROOT, SETTINGS

from .figures import pipeline
from .results import Results, chart
from .sources import TRIAL_QUESTIONS, md_tables, trial_summary

OUT = ROOT / "docs" / "out"
INK, INK2, ACCENT = RGBColor(0x19, 0x19, 0x19), RGBColor(0x66, 0x66, 0x66), RGBColor(0x25, 0x7D, 0xE0)
W, H = Inches(13.333), Inches(7.5)


def _text(slide, x, y, w, h, text, size=18, color=INK, bold=False):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.font.size = Pt(size)
        p.font.color.rgb = color
        p.font.bold = bold
        p.space_after = Pt(8)
    return box


def slide(prs, title, bullets=None, note=None):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bar = s.shapes.add_shape(1, 0, 0, Inches(0.18), H)
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    _text(s, Inches(0.6), Inches(0.4), Inches(12), Inches(0.9), title, size=30, bold=True)
    if bullets:
        _text(s, Inches(0.6), Inches(1.5), Inches(12), Inches(5.5), [f"•  {b}" for b in bullets], size=20)
    if note:
        s.notes_slide.notes_text_frame.text = note
    return s


def picture(s, path, top=None, max_w=None, max_h=None):
    if not path or not path.exists():
        return
    top, max_w, max_h = top or Inches(1.5), max_w or Inches(12.2), max_h or Inches(5.6)
    pic = s.shapes.add_picture(str(path), Inches(0.6), top)
    scale = min(max_w / pic.width, max_h / pic.height)
    pic.width, pic.height = int(pic.width * scale), int(pic.height * scale)
    pic.left = Emu(int((W - pic.width) / 2))


def table_slide(prs, title, rows, col_w, size=12, note=None):
    s = slide(prs, title, note=note)
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(1.5),
                               Inches(sum(col_w)), Inches(0.4 * len(rows)))
    tbl = shape.table
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = val
            for para in cell.text_frame.paragraphs:
                para.font.size = Pt(size)
                para.font.bold = i == 0
    return s


def build(author: str) -> None:
    res = Results()
    risks = md_tables()
    trial = trial_summary()
    OUT.mkdir(parents=True, exist_ok=True)
    diagram = ROOT / "docs" / "pipeline.png"
    pipeline(diagram)
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    s = prs.slides.add_slide(prs.slide_layouts[6])
    _text(s, Inches(0.8), Inches(2.3), Inches(11.5), Inches(1.6),
          "An Evidence-Checked Multi-Agent Research Assistant", size=40, bold=True)
    _text(s, Inches(0.8), Inches(4.0), Inches(11.5), Inches(1.5),
          [author, "Machine Learning, WSB 2026W  ·  Individual project  ·  Research track  ·  Agentic Workflows"],
          size=20, color=INK2)

    slide(prs, "1. Problem definition", [
        "Chatbots answer research questions fluently, but invent papers and misattribute claims",
        "A wrong answer with a real-looking citation is worse than no answer, and students can't easily tell",
        "Goal: every claim backed by a passage from a real paper, the process visible, unsupported claims flagged",
        "Constraints: zero budget, 8 GB laptop, free API tiers with tight limits",
    ], note="Start with a personal example of a chatbot citing a paper that does not say what it claims.")

    table_slide(prs, "2. Market: existing tools and the gap", [
        ["Tool", "What it does", "Gap"],
        ["Elicit", "Finds papers, extracts information into tables", "Paid tiers; claim checking not shown step by step"],
        ["Consensus", "Answers questions from scientific papers", "Closed; no view of how evidence was chosen"],
        ["scite", "Shows if later papers support a citation", "Checks citations, not a generated answer's claims"],
        ["Semantic Scholar", "Free academic search with summaries", "Does not compose or verify an answer"],
        ["Chat assistants", "Answer anything, sometimes with citations", "Citations not checked against quoted text"],
    ], [2.4, 4.9, 5.0], size=13, note="Descriptions are general, checked December 2026.")

    slide(prs, "2. Literature", [
        "RAG (Lewis et al., 2020): ground answers in retrieved documents",
        "ReAct (Yao et al., 2022): reason and call tools; my Search agent uses tool calling",
        "Chain-of-Verification (Dhuliawala et al., 2023): check claims separately to reduce hallucination",
        "BM25 + Reciprocal Rank Fusion (2009) and bge-small embeddings (2023): the hybrid search",
    ])

    table_slide(prs, "3. Idea structuring: research question and hypotheses", [
        ["", "Hypothesis", "Test"],
        ["H1", "Full system has more supported claims than one prompt", "Full vs baseline"],
        ["H2", "The Verifier makes the difference, especially on traps", "Full vs no verifier"],
        ["H3", "Hybrid search finds more evidence from the right papers", "Hybrid vs dense vs BM25"],
        ["H4", "Compression saves tokens without hurting quality", "Full vs no compression"],
    ], [0.8, 7.5, 4.0], size=15,
        note="Research question: does an explicit verify-and-retry step make cited answers more faithful, and at what cost?")

    s = slide(prs, "4. Technical: four agents, one shared state (LangGraph)")
    picture(s, diagram, top=Inches(1.7), max_h=Inches(3.6))
    _text(s, Inches(0.6), Inches(5.5), Inches(12), Inches(1.5),
          [f"4 LLM calls per question  ·  retry when > {SETTINGS.unsupported_threshold:.0%} of claims unsupported  ·  "
           f"max {SETTINGS.max_retries} retries  ·  references built by code"], size=18, color=INK2)

    slide(prs, "4. Technical: techniques and standards", [
        "Hybrid search: BM25 + bge-small embeddings, merged with Reciprocal Rank Fusion",
        f"Context compression: keep relevant sentences, about {SETTINGS.context_token_budget:,} tokens of evidence",
        "Persistent memory (SQLite) and a live agent trace with the model's reasoning",
        "Groq free tier (Gemini's free tier refused for my project); 3 models rotated",
        "Engineering: tests + lint in GitHub Actions, Docker, secrets in .env, config in one place",
    ])

    if "Not foreseen, occurred" in risks:
        rows = [["Risk that occurred", "Response"]] + [[r[1], r[3]] for r in risks["Not foreseen, occurred"][1:6]]
        table_slide(prs, "5. Risks: foreseen and occurred", rows, [5.4, 6.9], size=11,
                    note="Foreseen risks (quota, terms changing, judge bias, RAM, arXiv ranking, blocked pip) are in "
                         "the report. Highlight the silent PDF fallback: the live trace exposed it.")

    slide(prs, "6. Results: setup", [
        f"{res.n_questions() or 30} questions: factual, comparative and trap questions with false premises",
        "Baseline (1 prompt) vs full system vs 4 ablations",
        "Judge: Qwen (different model family from the GPT-OSS answer writer), checked against my own labels",
        "Plus a realistic scenario: classmates using the demo with their own questions",
    ])
    for name, title in [("quality", "6. Results: answer quality"), ("cost", "6. Results: what it costs"),
                        ("retrieval", "6. Results: hybrid vs single ranking")]:
        p = chart(res, name)
        if p:
            s = slide(prs, title)
            picture(s, p, top=Inches(1.6), max_h=Inches(5.4))
    if trial:
        table_slide(prs, f"6. Results: classmate trial ({trial['n']} people)",
                    [["Statement", "Average (1 to 5)"]] + [[TRIAL_QUESTIONS[k], "-" if v is None else f"{v:.1f}"]
                                                          for k, v in trial["means"].items()], [9.0, 3.0], size=15)

    slide(prs, "7. Observations", res.findings()[:3] + [
        "The quote check catches 'supported' claims whose evidence isn't really in the passage",
        "Silent fallbacks are dangerous: the trace exposed a blocked PDF library",
    ])

    s = slide(prs, "8. Demo")
    shot = ROOT / "docs" / "screenshot_trace.png"
    if shot.exists():
        picture(s, shot)
    else:
        _text(s, Inches(0.6), Inches(1.6), Inches(12), Inches(4),
              ["Live demo: ask a question and open 'Agent steps'.",
               "Then a trap question (retry and 'premise not supported'), then a repeat (answered from memory)."],
              size=20, color=INK2)

    slide(prs, "9. Contribution, limitations, next steps", [
        f"Individual project: {author} did all parts (AI coding assistant used for code and drafts, reviewed by me)",
        "Limitations: checks claims against retrieved text only; preprints; LLM judge; small question set",
        "Next: GraphRAG, OpenAlex as a second source, a supervisor agent vs this fixed pipeline",
    ])

    s = prs.slides.add_slide(prs.slide_layouts[6])
    _text(s, Inches(0.8), Inches(2.6), Inches(11.5), Inches(1.2), "Thank you. Questions?", size=40, bold=True)
    _text(s, Inches(0.8), Inches(3.9), Inches(11.5), Inches(1),
          "github.com/HEKNOWSME/evidence-checked-research-assistant", size=18, color=INK2)

    path = OUT / "Slides.pptx"
    prs.save(path)
    print(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="Your Name")
    build(ap.parse_args().author)
