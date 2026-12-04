"""Structure-aware chunking of Sphinx-generated Python documentation.

Reference documentation is not prose, so three element types are handled separately:

* API entries (``<dl class="py function|method|class|attribute|data">``): one chunk per entry,
  holding the signature, its description and its "Added/Changed/Deprecated in version" notes,
  so a version note never gets separated from the function it describes. Nested entries
  (methods inside a class) become their own chunks; the class chunk keeps only the class text.
* Tables: one chunk per row, serialised as ``header: cell`` pairs with the table's section title
  in front, so a row such as ``%V | ISO 8601 week ...`` survives on its own. Small tables are
  also stored whole.
* Everything else (paragraphs, lists, code examples, admonitions) is collected per section and
  split into overlapping windows that never cross a section boundary.

Every chunk keeps the document id, the section id and title, and the HTML anchor, which is
enough to cite it precisely (``<doc>.html#<anchor>``).
"""
from __future__ import annotations

import copy
import re
from collections import Counter
from dataclasses import asdict, dataclass, field

from bs4 import BeautifulSoup, NavigableString, Tag

from .config import ChunkingConfig

VERSION_NOTE_CLASSES = ("versionadded", "versionchanged", "deprecated", "versionremoved")
VERSION_RE = re.compile(r"(?:Added|Changed|Deprecated|Removed)(?: in| since)? version (\d+\.\d+)")
HEADING_RE = re.compile(r"^h[1-6]$")
_WS = re.compile(r"\s+")


@dataclass
class Chunk:
    chunk_id: str
    doc: str
    kind: str  # api_entry | table_row | table | prose
    section_id: str
    section_title: str
    anchor: str
    text: str
    entry_type: str = ""  # function, method, class, ... for api_entry chunks
    version_notes: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)

    @property
    def location(self) -> str:
        return f"{self.section_title} (#{self.anchor})"

    def embedding_text(self) -> str:
        """Text sent to the embedding model and to BM25: document and section give context."""
        return f"{self.doc} | {self.section_title}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(node: Tag | NavigableString | str) -> str:
    # HTML text nodes already carry their own spaces; joining with "" keeps
    # signatures intact ("os.path.getmtime(path)" rather than "os.path. getmtime ( path )").
    raw = node if isinstance(node, str) else node.get_text("")
    return _WS.sub(" ", raw.replace("¶", "")).strip()


def _code_text(node: Tag) -> str:
    """Keep line breaks inside code examples so they stay readable."""
    return "\n".join(line.rstrip() for line in node.get_text().splitlines() if line.strip())


def _block_text(node: Tag) -> str:
    if node.name == "pre" or "highlight" in (node.get("class") or []):
        return _code_text(node)
    if node.find("pre"):
        parts = []
        for child in node.children:
            if isinstance(child, Tag):
                parts.append(_block_text(child))
            elif str(child).strip():
                parts.append(clean_text(str(child)))
        return "\n".join(p for p in parts if p)
    return clean_text(node)


def _split_windows(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split text into windows of at most max_chars, cutting at sentence or line ends."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    windows, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = max(text.rfind(". ", start, end), text.rfind("\n", start, end))
            if cut > start + max_chars // 2:
                end = cut + 1
        windows.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [w for w in windows if w]


class _DocChunker:
    def __init__(self, doc_id: str, cfg: ChunkingConfig) -> None:
        self.doc_id = doc_id
        self.cfg = cfg
        self.chunks: list[Chunk] = []
        self._counter: Counter[str] = Counter()

    # -- emitting -----------------------------------------------------------------------
    def _emit(self, kind: str, section_id: str, section_title: str, anchor: str, text: str,
              entry_type: str = "", version_notes: list[str] | None = None) -> None:
        text = text.strip()
        if not text:
            return
        key = f"{self.doc_id}::{anchor}"
        n = self._counter[key]
        self._counter[key] += 1
        notes = version_notes if version_notes is not None else [
            m.group(0) for m in VERSION_RE.finditer(text)]
        versions = sorted(set(VERSION_RE.findall(" ".join(notes) or text)))
        self.chunks.append(Chunk(
            chunk_id=f"{key}::{n}", doc=self.doc_id, kind=kind, section_id=section_id,
            section_title=section_title, anchor=anchor, text=text, entry_type=entry_type,
            version_notes=notes, versions=versions))

    def _emit_prose(self, parts: list[str], section_id: str, section_title: str) -> None:
        text = "\n".join(p for p in parts if p.strip())
        for window in _split_windows(text, self.cfg.max_chars, self.cfg.overlap_chars):
            self._emit("prose", section_id, section_title, section_id, window)

    # -- element handlers ---------------------------------------------------------------
    def handle_table(self, table: Tag, section_id: str, section_title: str) -> None:
        caption = clean_text(table.caption) if table.caption else ""
        rows = table.find_all("tr")
        if not rows:
            return
        header_row = None
        thead = table.find("thead")
        if thead and thead.find("tr"):
            header_row = thead.find("tr")
        elif rows[0].find("th") and not rows[0].find("td"):
            header_row = rows[0]
        headers = [clean_text(c) for c in header_row.find_all(["th", "td"])] if header_row else []
        label = f"Table in '{section_title}'" + (f" ({caption})" if caption else "")

        row_texts = []
        for row in rows:
            if row is header_row:
                continue
            cells = [clean_text(c) for c in row.find_all(["th", "td"])]
            if not any(cells):
                continue
            if headers and len(headers) == len(cells):
                pairs = [f"{h or 'Item'}: {c}" for h, c in zip(headers, cells)]
                row_text = "; ".join(pairs)
            else:
                row_text = " | ".join(cells)
            row_texts.append(row_text)
            self._emit("table_row", section_id, section_title, section_id, f"{label}. {row_text}")

        whole = f"{label}.\n" + (" | ".join(headers) + "\n" if headers else "") + "\n".join(row_texts)
        if len(whole) <= self.cfg.whole_table_max_chars:
            self._emit("table", section_id, section_title, section_id, whole)

    def handle_entry(self, dl: Tag, section_id: str, section_title: str) -> None:
        dt = dl.find("dt", recursive=False)
        dd = dl.find("dd", recursive=False)
        if dt is None:
            return
        classes = dl.get("class") or []
        entry_type = next((c for c in classes if c != "py"), "entry")
        anchor = dt.get("id") or section_id
        signature = clean_text(dt)

        nested_entries: list[Tag] = []
        tables: list[Tag] = []
        body_text, notes = "", []
        if dd is not None:
            nested_entries = [d for d in dd.find_all("dl", class_="py")
                              if d.find_parent("dl", class_="py") is dl]
            tables = [t for t in dd.find_all("table") if t.find_parent("dl", class_="py") is dl]
            own = copy.copy(dd)
            for sub in own.find_all("dl", class_="py"):
                sub.decompose()
            for tbl in own.find_all("table"):
                tbl.decompose()
            notes = [clean_text(n) for n in own.find_all("div", class_=list(VERSION_NOTE_CLASSES))]
            body_text = "\n".join(_block_text(c) for c in own.children if isinstance(c, Tag))

        full = f"{signature}\n{body_text}".strip()
        limit = self.cfg.max_chars * 2
        if len(full) <= limit:
            self._emit("api_entry", section_id, section_title, anchor, full, entry_type, notes)
        else:  # very long entries: split the body, repeat the signature in every part
            parts = _split_windows(body_text, limit - len(signature) - 20, self.cfg.overlap_chars)
            for i, part in enumerate(parts, 1):
                self._emit("api_entry", section_id, section_title, anchor,
                           f"{signature} (part {i}/{len(parts)})\n{part}", entry_type, notes)

        entry_title = f"{section_title} > {signature.split('(')[0].strip()}"
        for tbl in tables:
            self.handle_table(tbl, section_id, entry_title)
        for sub in nested_entries:
            self.handle_entry(sub, section_id, section_title)

    def walk(self, container: Tag, section_id: str, section_title: str) -> None:
        prose: list[str] = []
        for child in container.children:
            if isinstance(child, NavigableString):
                if child.strip():
                    prose.append(clean_text(str(child)))
                continue
            if not isinstance(child, Tag):
                continue
            classes = child.get("class") or []
            if child.name == "section":
                self._emit_prose(prose, section_id, section_title)
                prose = []
                heading = child.find(HEADING_RE)
                title = clean_text(heading) if heading else section_title
                self.walk(child, child.get("id") or section_id, title)
            elif child.name == "dl" and "py" in classes:
                self._emit_prose(prose, section_id, section_title)
                prose = []
                self.handle_entry(child, section_id, section_title)
            elif child.name == "table":
                self._emit_prose(prose, section_id, section_title)
                prose = []
                self.handle_table(child, section_id, section_title)
            elif HEADING_RE.match(child.name or ""):
                continue  # the heading is carried as metadata
            elif child.find("dl", class_="py") or child.find("table") or child.find("section"):
                self._emit_prose(prose, section_id, section_title)
                prose = []
                self.walk(child, section_id, section_title)
            else:
                prose.append(_block_text(child))
        self._emit_prose(prose, section_id, section_title)


def chunk_html(doc_id: str, html: str, cfg: ChunkingConfig) -> list[Chunk]:
    soup = BeautifulSoup(html, "lxml")
    main = soup.select_one("div[role=main]") or soup.select_one("div.body") or soup.body
    if main is None:
        return []
    for link in main.select("a.headerlink"):
        link.decompose()
    first = main.find("section")
    top_id = first.get("id", doc_id) if first else doc_id
    heading = main.find(HEADING_RE)
    chunker = _DocChunker(doc_id, cfg)
    chunker.walk(main, top_id, clean_text(heading) if heading else doc_id)
    return chunker.chunks
