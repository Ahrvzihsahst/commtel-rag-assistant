from rag.chunking import chunk_html


def _all_chunks(cfg):
    out = []
    for src in cfg.corpus.documents:
        out += chunk_html(src.id, (cfg.path(cfg.corpus.dir) / src.file).read_text(encoding="utf-8"),
                          cfg.chunking)
    return out


def test_ids_unique_and_docs_known(test_cfg):
    chunks = _all_chunks(test_cfg)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert {c.doc for c in chunks} == {d.id for d in test_cfg.corpus.documents}


def test_table_row_survives_as_its_own_chunk(test_cfg):
    rows = [c for c in _all_chunks(test_cfg) if c.kind == "table_row" and "Directive: %V;" in c.text]
    assert len(rows) == 1
    assert "ISO 8601 week" in rows[0].text and "Monday" in rows[0].text


def test_function_entry_keeps_signature_and_version_note(test_cfg):
    c = next(c for c in _all_chunks(test_cfg) if c.anchor == "datetime.datetime.utcnow")
    assert c.kind == "api_entry" and c.text.startswith("classmethod datetime.utcnow()")
    assert "Deprecated since version 3.12" in c.text and c.versions == ["3.12"]


def test_nested_method_is_not_duplicated_in_class_chunk(test_cfg):
    chunks = _all_chunks(test_cfg)
    cls = [c for c in chunks if c.anchor == "datetime.datetime"]
    assert cls and all("utcnow()" not in c.text.split("\n")[0] for c in cls)
    assert any(c.anchor == "datetime.datetime.utcnow" for c in chunks)
