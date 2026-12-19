from conftest import FakeLLM

from eval import metrics
from eval.judge import answer_for_judging, judge
from eval.run_eval import run_one

Q = {"id": "q01", "type": "factual", "question": "How does QLoRA reduce memory compared with LoRA?",
     "relevant_ids": ["2305.14314", "9999.99999"]}


def test_run_one_and_judge_every_system(memory, embedder):
    llm = FakeLLM()
    rows = [run_one(s, Q, llm, memory, embedder) for s in metrics.SYSTEMS]
    judged = [{"qid": r["qid"], "system": r["system"], **judge(llm, r)} for r in rows]
    df = metrics.build_frame(rows, judged)
    summary = metrics.summarise(df)
    full = summary[summary.system == "full"].iloc[0]
    assert full.citation_validity == 1.0
    assert full.supported_claim_rate == 0.5
    assert full.recall == 0.5
    assert summary.seconds_per_q.notna().all()   # every system now has a latency


def test_citations_rewritten_for_judge():
    rec = {"report": "A [1]. B [2].\n\n**Could not be verified** (left out):\n- C",
           "references": [{"n": 1, "id": "2106.09685"}, {"n": 2, "id": "2305.14314"}]}
    out = answer_for_judging(rec)
    assert out == "A [arXiv:2106.09685]. B [arXiv:2305.14314]."


def test_baseline_citation_validity_catches_unretrieved_ids():
    row = {"system": "baseline", "report": "x [arXiv:2106.09685] y [arXiv:1234.56789]", "paper_ids": ["2106.09685"]}
    assert metrics.citation_validity(row) == 0.5
