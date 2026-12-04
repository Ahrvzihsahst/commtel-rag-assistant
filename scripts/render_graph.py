"""Write the compiled graph's Mermaid diagram to docs/graph.mmd (and a PNG if possible).

Usage:  python scripts/render_graph.py
The PNG step uses LangGraph's renderer, which may need network access; the Mermaid file
never does.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import load_config  # noqa: E402
from rag.graph import Workflow  # noqa: E402


def main() -> None:
    cfg = load_config()
    graph = Workflow(cfg, store=None, retriever=None, llm=None).build()  # type: ignore[arg-type]
    drawable = graph.get_graph()
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "graph.mmd").write_text(drawable.draw_mermaid(), encoding="utf-8")
    print(f"wrote {out / 'graph.mmd'}")
    try:
        (out / "graph.png").write_bytes(drawable.draw_mermaid_png())
        print(f"wrote {out / 'graph.png'}")
    except Exception as exc:  # noqa: BLE001
        print(f"PNG not rendered ({type(exc).__name__}); paste graph.mmd into any Mermaid viewer")


if __name__ == "__main__":
    main()
