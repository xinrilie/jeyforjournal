# Jejak Backend

Jejak: asisten catatan pribadi. Backend FastAPI untuk tanya-jawab catatan di `vault/` (RAG: fastembed ONNX lokal + Groq).

Index pencarian di-precompute oleh GitHub Actions ke `../index/` setiap catatan berubah.

## Jalankan lokal

```powershell
cd backend
$env:GROQ_API_KEY="gsk-..."
$env:API_KEY="token-pribadi"
D:\Python312\python.exe -X utf8 -m uvicorn jejak.main:app --app-dir src --reload
```

```powershell
# Sync index dari vault di repo root
curl -X POST http://localhost:8000/api/vault/sync -H "X-API-Key: token-pribadi"
curl http://localhost:8000/api/vault/status -H "X-API-Key: token-pribadi"
curl -X POST http://localhost:8000/api/chat -H "X-API-Key: token-pribadi" -H "Content-Type: application/json" -d '{"query":"Bagaimana doa agar hati tidak terbolak-balik?"}'
```

## Endpoint

| Endpoint | Auth | Fungsi |
|---|---|---|
| `GET /health` | - | health check |
| `POST /api/vault/sync` | `X-API-Key` | git pull + re-index vault |
| `POST /api/vault/webhook` | signature GitHub | trigger sync otomatis saat push |
| `GET /api/vault/status` | `X-API-Key` | status/progress indexing |
| `POST /api/chat` | `X-API-Key` | tanya jawab RAG (+ cuplikan sumber) |
| `GET /api/note?path=...` | `X-API-Key` | baca isi lengkap satu catatan vault |
| `POST /api/vault/upload` | `X-API-Key` | upload zip vault (alternatif) |

## Webhook GitHub

1. Repo -> Settings -> Webhooks -> Add webhook
2. Payload URL: `https://<backend>/api/vault/webhook`
3. Content type: `application/json`
4. Secret: sama dengan env `GITHUB_WEBHOOK_SECRET`
5. Event: hanya `push`

## Env

- `GROQ_API_KEY`, `API_KEY`, `GITHUB_WEBHOOK_SECRET`
- `USE_PREBUILT_INDEX=1`, `DATA_DIR=...`, `VAULT_DIR=...`
- `ALLOWED_ORIGINS` (default `*`)

Start command:

```bash
uvicorn jejak.main:app --app-dir src --host 127.0.0.1 --port 20133
```

Setelah deploy pertama, panggil `POST /api/vault/sync` sekali untuk load index prebuilt dari repo.
