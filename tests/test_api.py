import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from rag import api  # noqa: E402


@pytest.fixture
def client_factory(make_services, monkeypatch):
    def _make(services=None, fail=None, **llm_kwargs):
        def fake_load(cfg=None, **_):
            if fail:
                raise fail
            return services or make_services(**llm_kwargs)
        monkeypatch.setattr(api, "load_services", fake_load)
        monkeypatch.setattr(api.CONFIG.api, "warmup", False)
        return TestClient(api.app)
    return _make


def test_answer_200(client_factory):
    with client_factory() as c:
        r = c.post("/query", json={"question": "What does os.path.getmtime return?"})
    assert r.status_code == 200
    body = r.json()
    assert body["termination"] == "answered" and "request_id" in body and "id" not in body


def test_refusal_is_200(client_factory):
    with client_factory(grade="insufficient") as c:
        r = c.post("/query", json={"question": "shutil.copytree dirs_exist_ok default?"})
    assert r.status_code == 200 and r.json()["refused"] is True


@pytest.mark.parametrize("payload", [{"question": ""}, {"question": "  "}, {}, {"question": 5},
                                     {"question": "x" * 5000}])
def test_validation_422(client_factory, payload):
    with client_factory() as c:
        assert c.post("/query", json=payload).status_code == 422


def test_wrong_content_type_415(client_factory):
    with client_factory() as c:
        r = c.post("/query", content="question=hi", headers={"Content-Type": "text/plain"})
    assert r.status_code == 415


def test_malformed_json_400(client_factory):
    with client_factory() as c:
        r = c.post("/query", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 400


def test_llm_unavailable_503(client_factory):
    with client_factory(available=False) as c:
        r = c.post("/query", json={"question": "What does os.path.getmtime return?"})
    assert r.status_code == 503 and "unavailable" in r.json()["detail"]


def test_missing_index_503(client_factory):
    with client_factory(fail=FileNotFoundError("No index. Run `python ingest.py` first.")) as c:
        assert c.post("/query", json={"question": "hello there"}).status_code == 503
        assert c.get("/documents").status_code == 503


def test_timeout_504(client_factory, monkeypatch):
    monkeypatch.setattr(api.CONFIG.api, "request_timeout_s", 0.2)
    with client_factory(delay=0.3) as c:
        r = c.post("/query", json={"question": "What does os.path.getmtime return?"})
    assert r.status_code == 504 and r.json()["termination"] == "timeout"


def test_documents(client_factory):
    with client_factory() as c:
        r = c.get("/documents")
    assert r.status_code == 200
    names = {d["name"] for d in r.json()["documents"]}
    assert names == {"datetime", "pathlib", "os.path", "itertools"}
    assert all(d["chunk_count"] > 0 and d["ingested_at"] for d in r.json()["documents"])
