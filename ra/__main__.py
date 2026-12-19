"""Command line:  python -m ra "How does QLoRA reduce memory use?"  [--profile dev|demo] [--save file.json]

--save writes the full trace, which the Streamlit app can replay as a saved example."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import SETTINGS, RunOptions
from .graph import NODE_LABELS, Deps, stream
from .llm import LLMClient
from .memory import Memory
from .retrieval.embedder import FastEmbedder


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--profile", default=None, help="dev (Gemini) or demo (Groq)")
    ap.add_argument("--save", default=None, help="write the trace to this JSON file")
    ap.add_argument("--no-memory", action="store_true")
    args = ap.parse_args()

    llm = LLMClient(args.profile)
    deps = Deps(llm=llm, memory=Memory(), embedder=FastEmbedder.shared(), settings=SETTINGS)
    t0 = time.time()
    trace, final = [], {}
    for node, update in stream(deps, args.question, RunOptions(use_memory=not args.no_memory)):
        trace.append([node, update])
        if node == "event":
            print(f"[{time.time() - t0:5.1f}s]   {update['agent']}: {update['text']}", file=sys.stderr)
            continue
        final.update({k: v for k, v in update.items() if k != "usage"})
        print(f"[{time.time() - t0:5.1f}s] {NODE_LABELS.get(node, node)} done", file=sys.stderr)

    print("\n" + final.get("report", "(no report)") + "\n")
    for r in final.get("references", []):
        print(f"[{r['n']}] {r['title']} ({r['published'][:4]}) {r['url']}")
    print(f"\n{llm.name}: {llm.calls} calls, {llm.input_tokens} in / {llm.output_tokens} out tokens, "
          f"{time.time() - t0:.1f}s", file=sys.stderr)

    if args.save:
        out = {"question": args.question, "provider": llm.name, "seconds": round(time.time() - t0, 1),
               "trace": trace}
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved trace to {args.save}", file=sys.stderr)


if __name__ == "__main__":
    main()
