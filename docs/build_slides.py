"""Build the presentation:  python -m docs.build_slides [--author "Name"]
Output: docs/out/Slides.pptx (16:9). Numbers and charts come from the evaluation results.
Put a screenshot of the app's live trace at docs/screenshot_trace.png and it is added to slide 6."""
from __future__ import annotations

import argparse

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

from ra.config import ROOT, SETTINGS

from .figures import pipeline
from .results import Results, chart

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


def picture(s, path, top=Inches(1.5), max_w=Inches(12.2), max_h=Inches(5.6)):
    if not path or not path.exists():
        return
    pic = s.shapes.add_picture(str(path), Inches(0.6), top)
    scale = min(max_w / pic.width, max_h / pic.height)
    pic.width, pic.height = int(pic.width * scale), int(pic.height * scale)
    pic.left = Emu(int((W - pic.width) / 2))


def build(author: str) -> None:
    res = Results()
    OUT.mkdir(parents=True, exist_ok=True)
    diagram = ROOT / "docs" / "pipeline.png"
    pipeline(diagram)
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H

    s = prs.slides.add_slide(prs.slide_layouts[6])
    _text(s, Inches(0.8), Inches(2.3), Inches(11.5), Inches(1.6),
          "An Evidence-Checked Multi-Agent Research Assistant", size=40, bold=True)
    _text(s, Inches(0.8), Inches(4.0), Inches(11.5), Inches(1.5),
          [author, "Machine Learning, WSB 2026W  ·  Agentic Workflows"], size=20, color=INK2)

    slide(prs, "The problem", [
        "Chatbots answer research questions fluently, but they invent papers and misattribute claims",
        "A wrong answer with a real-looking citation is worse than no answer",
        "Question: does an explicit verify-and-retry step make cited answers more faithful, and what does it cost?",
    ], note="Start with a personal example of a chatbot citing a paper that does not say what it claims.")

    s = slide(prs, "Four agents, one shared state (LangGraph)")
    picture(s, diagram, top=Inches(1.7), max_h=Inches(3.6))
    _text(s, Inches(0.6), Inches(5.5), Inches(12), Inches(1.5),
          [f"4 LLM calls per question  ·  retry when > {SETTINGS.unsupported_threshold:.0%} of claims unsupported  ·  "
           f"max {SETTINGS.max_retries} retries"], size=18, color=INK2)

    slide(prs, "What each agent does", [
        "Search: the model picks arXiv queries by calling a search tool (tool calling)",
        "Reader: hybrid search over PDF chunks, compression, then short claims that cite passages",
        "Verifier: labels each claim and quotes its evidence; code checks the quote really exists",
        "Writer: answers from verified claims only; references are built by code, so they can't be invented",
    ])

    slide(prs, "Course techniques", [
        "Hybrid search: BM25 keywords + bge-small embeddings, merged with Reciprocal Rank Fusion",
        f"Context compression: keep only relevant sentences, about {SETTINGS.context_token_budget:,} tokens of evidence",
        "Persistent memory: SQLite stores answers, papers and embeddings; repeated questions cost 0 API calls",
    ])

    s = slide(prs, "Live agent trace (demo)")
    shot = ROOT / "docs" / "screenshot_trace.png"
    if shot.exists():
        picture(s, shot)
    else:
        _text(s, Inches(0.6), Inches(1.6), Inches(12), Inches(4),
              ["Live demo here.", "Each agent's panel appears as it finishes: queries, ranked passages, "
               "verdicts with quoted evidence, retries.",
               "(Save a screenshot as docs/screenshot_trace.png to put it on this slide.)"], size=20, color=INK2)

    slide(prs, "Zero cost: Gemini and Groq, each where it is allowed", [
        "Gemini terms: only paid services may be offered to users in the EEA. Poland is in the EEA",
        "Plan: Gemini privately, Groq for the public demo. Then Google refused the free tier for my project",
        "One setting moved everything to Groq the same day; the evaluated system is the demo system",
        "Groq free limits are tight (about 100 requests/day, 8K tokens/min per model)",
        f"Model rotation, compression, {SETTINGS.session_cap} questions per visitor, memory, saved runs as fallback",
        "Docker image: runs the same on Windows, Mac and Linux",
    ])

    slide(prs, "Evaluation setup", [
        f"{res.n_questions() or 30} questions: factual, comparative and trap questions with false premises",
        "Baseline (1 prompt) vs full system vs 4 ablations: no verifier, dense only, BM25 only, no compression",
        "Metrics: claims supported (LLM judge, hand-checked sample), valid citations, traps flagged, "
        "evidence precision, tokens, seconds",
    ])

    for name, title in [("quality", "Results: answer quality"), ("cost", "Results: what it costs"),
                        ("retrieval", "Results: hybrid vs single ranking")]:
        p = chart(res, name)
        if p:
            s = slide(prs, title)
            picture(s, p, top=Inches(1.6), max_h=Inches(5.4))

    slide(prs, "Key findings", res.findings()[:5])

    slide(prs, "Limitations and next steps", [
        "The Verifier checks claims against retrieved text, not whether the paper is right",
        "The judge is an LLM too; I measured its agreement with my own labels",
        "arXiv search ranking is weak; OpenAlex as a second source would help",
        "Next: GraphRAG over papers and methods, and a supervisor agent compared with this fixed pipeline",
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
