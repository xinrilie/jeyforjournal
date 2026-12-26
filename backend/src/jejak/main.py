"""FastAPI app: sync vault from git, index notes, chat with the vault."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import os
import shutil
import subprocess
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from jejak.embeddings import DEFAULT_MODEL, Embedder, LocalEmbedder
from jejak.indexer import Indexer, IndexStatus
from jejak.llm import GroqLLM, LLM
from jejak.rag import answer_question
from jejak.vault import extract_vault_zip, parse_markdown, parse_vault_dir

logger = logging.getLogger(__name__)

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_VAULT_DIR = REPO_ROOT / "vault"
PREBUILT_INDEX_DIR = REPO_ROOT / "index"


class ChatRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)


def git_pull(repo_dir: Path) -> None:
    """Fast-forward pull from origin. No-op when repo_dir is not a git checkout."""
    if not (repo_dir / ".git").exists():
        return
    result = subprocess.run(
        ["git", "-C", str(repo_dir), "pull", "--ff-only"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip() or "git pull gagal"
        raise RuntimeError(message)


def verify_github_signature(body: bytes, signature: str | None, secret: str) -> bool:
    if not signature or not signature.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(signature, expected)


def create_app(
    embedder: Embedder | None = None,
    llm: LLM | None = None,
    data_dir: Path | None = None,
    vault_dir: Path | None = None,
    api_key: str | None = None,
    webhook_secret: str | None = None,
) -> FastAPI:
    data_path = Path(data_dir or os.getenv("DATA_DIR", "./data"))
    vault_path = Path(vault_dir) if vault_dir is not None else Path(os.getenv("VAULT_DIR") or DEFAULT_VAULT_DIR)
    resolved_api_key = api_key if api_key is not None else os.getenv("API_KEY", "")
    resolved_webhook_secret = webhook_secret if webhook_secret is not None else os.getenv("GITHUB_WEBHOOK_SECRET", "")
    use_prebuilt = os.getenv("USE_PREBUILT_INDEX", "").lower() in {"1", "true", "yes"}

    embedder = embedder or LocalEmbedder(os.getenv("EMBED_MODEL", DEFAULT_MODEL))
    indexer = Indexer(embedder=embedder, index_dir=data_path / "index")
    state: dict[str, object] = {"llm": llm, "note_root": vault_path}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not indexer.load_existing() and use_prebuilt:
            indexer.load_existing(PREBUILT_INDEX_DIR)
        yield

    app = FastAPI(title="Jejak API", lifespan=lifespan)
    app.state.indexer = indexer
    app.state.data_path = data_path
    app.state.vault_path = vault_path

    origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if not resolved_api_key:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, resolved_api_key):
            raise HTTPException(status_code=401, detail="API key tidak valid")

    def get_llm() -> LLM:
        if state["llm"] is None:
            try:
                state["llm"] = GroqLLM()
            except ValueError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return state["llm"]  # type: ignore[return-value]

    async def sync_and_index() -> None:
        state["note_root"] = vault_path
        try:
            await asyncio.to_thread(git_pull, vault_path)
            if use_prebuilt and indexer.load_existing(PREBUILT_INDEX_DIR):
                return
            notes = await asyncio.to_thread(parse_vault_dir, vault_path)
        except Exception as exc:
            logger.exception("Sync vault gagal")
            indexer.status = IndexStatus(
                status="error",
                progress=0.0,
                note_count=indexer.status.note_count,
                error=f"Sync gagal: {exc}",
            )
            return
        indexer.mark_indexing(notes)
        await indexer.index_async(notes)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/vault/upload", dependencies=[Depends(require_api_key)])
    async def upload_vault(
        file: Annotated[UploadFile, File()],
        background: BackgroundTasks,
    ) -> dict[str, object]:
        if not file.filename or not file.filename.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="File harus berupa .zip vault Obsidian")

        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".zip")
        tmp_path = Path(tmp_name)
        size = 0
        try:
            with os.fdopen(tmp_fd, "wb") as tmp:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Ukuran zip maksimal 100MB")
                    tmp.write(chunk)
            uploaded_dir = data_path / "vaults" / "default"
            shutil.rmtree(uploaded_dir, ignore_errors=True)
            try:
                notes = extract_vault_zip(tmp_path, uploaded_dir)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

        state["note_root"] = uploaded_dir
        indexer.mark_indexing(notes)
        background.add_task(indexer.index_async, notes)
        return {"vault_id": "default", "note_count": len(notes), "status": "indexing"}

    @app.post("/api/vault/sync", dependencies=[Depends(require_api_key)])
    async def sync_vault(background: BackgroundTasks) -> dict[str, str]:
        background.add_task(sync_and_index)
        return {"status": "syncing"}

    @app.post("/api/vault/webhook")
    async def github_webhook(request: Request, background: BackgroundTasks) -> dict[str, str]:
        if not resolved_webhook_secret:
            raise HTTPException(status_code=503, detail="GITHUB_WEBHOOK_SECRET belum di-set")
        body = await request.body()
        signature = request.headers.get("X-Hub-Signature-256")
        if not verify_github_signature(body, signature, resolved_webhook_secret):
            raise HTTPException(status_code=401, detail="Signature tidak valid")
        background.add_task(sync_and_index)
        return {"status": "triggered"}

    @app.get("/api/vault/status", dependencies=[Depends(require_api_key)])
    async def vault_status() -> dict[str, object]:
        return asdict(indexer.status)

    @app.post("/api/chat", dependencies=[Depends(require_api_key)])
    async def chat(request: ChatRequest) -> dict[str, object]:
        if indexer.status.status != "ready" or indexer.store is None:
            raise HTTPException(status_code=409, detail="Vault belum siap. Tunggu indexing selesai.")
        llm_client = get_llm()
        try:
            result = await asyncio.to_thread(
                answer_question, request.query, embedder, indexer.store, llm_client
            )
        except Exception as exc:
            try:
                from groq import RateLimitError
            except ImportError:
                RateLimitError = None  # type: ignore[assignment,misc]
            if RateLimitError is not None and isinstance(exc, RateLimitError):
                raise HTTPException(status_code=429, detail="Kuota Groq habis. Coba lagi setelah reset (UTC midnight).") from exc
            logger.exception("Chat failed")
            raise HTTPException(status_code=502, detail="Gagal mendapatkan jawaban dari LLM") from exc
        return {
            "answer": result.answer,
            "sources": [{"path": s.path, "title": s.title, "excerpt": s.excerpt} for s in result.sources],
        }

    @app.get("/api/note", dependencies=[Depends(require_api_key)])
    async def read_note(path: str) -> dict[str, str]:
        root = Path(state.get("note_root") or vault_path).resolve()
        try:
            target = (root / path).resolve()
            target.relative_to(root)
        except (ValueError, OSError):
            raise HTTPException(status_code=400, detail="Path catatan tidak valid") from None
        if target.suffix.lower() != ".md" or not target.is_file():
            raise HTTPException(status_code=404, detail="Catatan tidak ditemukan")
        raw = await asyncio.to_thread(target.read_text, encoding="utf-8", errors="ignore")
        normalized = path.replace("\\", "/")
        note = parse_markdown(normalized, raw)
        return {"path": note.path, "title": note.title, "content": note.body}

    return app


app = create_app()
