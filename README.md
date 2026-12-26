# Jejak

Asisten catatan pribadi. Tanya konsep fiqih, hadits, ayat, atau akhlak, lalu Jejak menjawab berdasarkan catatan kajian di vault ini — bukan dari ingatan model — dan menyertakan catatan sumbernya.

Repo ini menggabungkan dua hal:

- `vault/` — catatan kajian pribadi (fiqih, hadits, ayat, aqidah, akhlak, sirah, doa, dan lainnya) dalam format Obsidian Markdown
- `backend/` — API RAG (retrieval-augmented generation) untuk mencari dan menjawab dari catatan tersebut

## Cara kerja

```
push catatan ke GitHub
        │
        ▼
GitHub webhook ──► POST /api/vault/webhook
        │
        ▼
GitHub Actions (push vault) ──► build index (fastembed ONNX) ──► commit index/
        │
        ▼
push/commit ──► webhook ──► git pull ──► load index prebuilt
        │
        ▼
tanya di chat ──► cari chunk paling relevan ──► Groq LLM ──► jawaban + sumber
```

- Embedding berjalan lokal dengan fastembed (ONNX), ringan di CPU
- LLM memakai Groq API (model `openai/gpt-oss-120b`, bisa diganti via `GROQ_MODEL`)
- Index di-precompute GitHub Actions dan disimpan di `index/` (`vectors.npy` + `chunks.json`), cocok untuk Render free yang filesystem-nya ephemeral
- Endpoint API dilindungi `X-API-Key`; webhook diverifikasi dengan signature HMAC GitHub

## Struktur repo

```
.
├── README.md
├── backend/
│   ├── src/jejak/        # vault parser, embeddings, vector store, indexer, RAG, FastAPI
│   ├── tests/            # pytest
│   └── README.md         # cara jalan lokal, endpoint, env, setup webhook
├── vault/                # catatan Obsidian
│   ├── Fiqih/
│   ├── Hadist/
│   ├── Ayat/
│   ├── ...
│   └── _MOC-Kajian.md
├── index/                # index embedding prebuilt (auto-generated)
├── render.yaml           # blueprint deploy Render (free)
└── graphify-out/         # knowledge graph catatan (generated)
```

## Status

- [x] Backend: sync vault dari git, indexing, RAG chat, webhook, API key
- [x] Test suite backend (26 test)
- [ ] Frontend PWA (mobile-first)
- [ ] Deploy backend (Hugging Face Spaces free / Render) + frontend (Vercel)

Detail menjalankan backend: lihat [`backend/README.md`](backend/README.md).
