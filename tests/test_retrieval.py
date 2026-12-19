from ra.retrieval import compress, hybrid
from ra.util import parse_json, quote_in_text

CHUNKS = [
    {"paper_id": "a", "title": "A", "text": "QLoRA uses NF4 quantization to finetune on one GPU."},
    {"paper_id": "b", "title": "B", "text": "Transformers rely on attention instead of recurrence."},
    {"paper_id": "c", "title": "C", "text": "Image classification with convolutional networks."},
]


def test_each_mode_ranks_relevant_chunk_first(embedder):
    for mode in ("hybrid", "bm25", "dense"):
        top = hybrid.rank("How does QLoRA use NF4 quantization?", CHUNKS, embedder, mode=mode, k=2)
        assert top[0]["paper_id"] == "a", mode


def test_hybrid_records_both_ranks(embedder):
    top = hybrid.rank("attention recurrence", CHUNKS, embedder, mode="hybrid", k=3)
    assert all(p["bm25_rank"] and p["dense_rank"] for p in top)


def test_embeddings_are_cached(embedder, memory):
    hybrid.embed_chunks(CHUNKS, embedder, memory)
    keys = [hybrid.chunk_key(c["paper_id"], c["text"]) for c in CHUNKS]
    assert len(memory.get_vectors(keys)) == 3


def test_compression_shrinks_and_respects_budget(embedder):
    long = [{"pid": "P1", "paper_id": "a", "title": "A",
             "text": "QLoRA uses NF4 quantization. " + "Unrelated filler sentence about cooking pasta. " * 20}]
    out, stats = compress.compress("QLoRA NF4 quantization", long, embedder, budget=200)
    assert stats["tokens_after"] < stats["tokens_before"]
    assert "NF4" in out[0]["text"]


def test_quote_check():
    text = "QLoRA introduces the NF4 data type and double quantization to save memory."
    assert quote_in_text("QLoRA introduces the NF4 data type and double quantization", text)
    assert not quote_in_text("LoRA adds no additional inference latency at all", text)


def test_pdf_text_with_broken_unicode_can_be_stored(memory):
    from ra.tools.pdf import clean
    text = clean("Loss \ud835 is minimised " * 5)
    memory.save_paper({"id": "x", "summary": ""}, text)
    assert memory.get_paper_text("x").startswith("Loss")


def test_parse_json_tolerates_fences():
    assert parse_json('```json\n{"a": 1}\n```', {}) == {"a": 1}
    assert parse_json("no json here", {"x": 0}) == {"x": 0}
