import io
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from jejak.main import create_app


class FakeEmbedder:
    def embed(self, texts):
        return np.ones((len(texts), 2), dtype=np.float32)


class FakeLLM:
    def generate(self, prompt):
        return "jawaban dari catatan"


def make_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("vault/Fiqih/Puasa.md", "# Puasa Arafah\n\nPuasa Arafah sunnah.")
        zf.writestr("vault/notes.txt", "bukan md")
    return buf.getvalue()


def make_client(tmp_path: Path) -> TestClient:
    app = create_app(embedder=FakeEmbedder(), llm=FakeLLM(), data_dir=tmp_path)
    return TestClient(app)


def test_health(tmp_path: Path):
    with make_client(tmp_path) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_upload_status_chat_flow(tmp_path: Path):
    with make_client(tmp_path) as client:
        r = client.post(
            "/api/vault/upload",
            files={"file": ("vault.zip", make_zip(), "application/zip")},
        )
        assert r.status_code == 200
        upload = r.json()
        assert upload["note_count"] == 1

        status = client.get("/api/vault/status").json()
        assert status["status"] == "ready"
        assert status["note_count"] == 1

        chat = client.post("/api/chat", json={"query": "Apa hukum puasa Arafah?"})
        assert chat.status_code == 200
        body = chat.json()
        assert body["answer"] == "jawaban dari catatan"
        assert body["sources"][0]["path"] == "Fiqih/Puasa.md"


def test_chat_before_vault_ready_returns_409(tmp_path: Path):
    with make_client(tmp_path) as client:
        r = client.post("/api/chat", json={"query": "halo"})
    assert r.status_code == 409


def test_upload_rejects_non_zip(tmp_path: Path):
    with make_client(tmp_path) as client:
        r = client.post(
            "/api/vault/upload",
            files={"file": ("vault.txt", b"hello", "text/plain")},
        )
    assert r.status_code == 400


def make_vault(vault_dir: Path, extra: str = "") -> None:
    vault_dir.mkdir(parents=True, exist_ok=True)
    (vault_dir / "Fiqih").mkdir(exist_ok=True)
    (vault_dir / "Fiqih" / "Puasa.md").write_text("# Puasa Arafah\n\nPuasa Arafah sunnah." + extra, encoding="utf-8")


def test_sync_indexes_vault_dir(tmp_path: Path):
    vault_dir = tmp_path / "vault"
    make_vault(vault_dir)
    app = create_app(embedder=FakeEmbedder(), llm=FakeLLM(), data_dir=tmp_path / "data", vault_dir=vault_dir)
    with TestClient(app) as client:
        r = client.post("/api/vault/sync")
        assert r.status_code == 200
        status = client.get("/api/vault/status").json()
        assert status["status"] == "ready"
        assert status["note_count"] == 1

        make_vault(vault_dir, " Tambahan baru.")
        r = client.post("/api/vault/sync")
        assert r.status_code == 200
        assert client.get("/api/vault/status").json()["note_count"] == 1

        chat = client.post("/api/chat", json={"query": "Apa hukum puasa Arafah?"})
        assert chat.status_code == 200
        assert chat.json()["sources"][0]["path"] == "Fiqih/Puasa.md"


def test_api_key_protects_endpoints_but_not_health(tmp_path: Path):
    app = create_app(embedder=FakeEmbedder(), llm=FakeLLM(), data_dir=tmp_path, vault_dir=tmp_path / "vault", api_key="rahasia")
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/vault/status").status_code == 401
        assert client.get("/api/vault/status", headers={"X-API-Key": "salah"}).status_code == 401
        assert client.get("/api/vault/status", headers={"X-API-Key": "rahasia"}).status_code == 200
        assert client.post("/api/chat", json={"query": "halo"}).status_code == 401
        assert client.post("/api/vault/sync").status_code == 401


def test_webhook_rejects_missing_or_invalid_signature(tmp_path: Path):
    app = create_app(
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
        data_dir=tmp_path,
        vault_dir=tmp_path / "vault",
        webhook_secret="s3cret",
    )
    with TestClient(app) as client:
        assert client.post("/api/vault/webhook", content=b"{}").status_code == 401
        r = client.post(
            "/api/vault/webhook",
            content=b"{}",
            headers={"X-Hub-Signature-256": "sha256=deadbeef"},
        )
        assert r.status_code == 401


def test_webhook_valid_signature_triggers_sync(tmp_path: Path):
    import hashlib
    import hmac

    vault_dir = tmp_path / "vault"
    make_vault(vault_dir)
    app = create_app(
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
        data_dir=tmp_path / "data",
        vault_dir=vault_dir,
        webhook_secret="s3cret",
    )
    body = b'{"ref":"refs/heads/main"}'
    sig = "sha256=" + hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    with TestClient(app) as client:
        r = client.post("/api/vault/webhook", content=body, headers={"X-Hub-Signature-256": sig})
        assert r.status_code == 200
        status = client.get("/api/vault/status").json()
        assert status["status"] == "ready"
        assert status["note_count"] == 1


def test_webhook_without_secret_returns_503(tmp_path: Path):
    app = create_app(
        embedder=FakeEmbedder(),
        llm=FakeLLM(),
        data_dir=tmp_path,
        vault_dir=tmp_path / "vault",
        webhook_secret="",
    )
    with TestClient(app) as client:
        r = client.post("/api/vault/webhook", content=b"{}")
    assert r.status_code == 503


def test_note_endpoint_returns_content_and_rejects_traversal(tmp_path: Path):
    vault_dir = tmp_path / "vault"
    make_vault(vault_dir)
    (tmp_path / "secret.md").write_text("# Rahasia", encoding="utf-8")
    app = create_app(embedder=FakeEmbedder(), llm=FakeLLM(), data_dir=tmp_path / "data", vault_dir=vault_dir, api_key="rahasia")
    headers = {"X-API-Key": "rahasia"}
    with TestClient(app) as client:
        assert client.get("/api/note", params={"path": "Fiqih/Puasa.md"}).status_code == 401
        ok = client.get("/api/note", params={"path": "Fiqih/Puasa.md"}, headers=headers)
        assert ok.status_code == 200
        body = ok.json()
        assert body["title"] == "Puasa Arafah"
        assert "Puasa Arafah sunnah." in body["content"]
        assert client.get("/api/note", params={"path": "../secret.md"}, headers=headers).status_code == 400
        assert client.get("/api/note", params={"path": "Fiqih/Tidak Ada.md"}, headers=headers).status_code == 404
