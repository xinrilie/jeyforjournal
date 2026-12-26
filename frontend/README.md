# Jejak Frontend (PWA)

Static PWA vanilla JS untuk backend Jejak. Tanpa build step.

## Jalankan lokal

```powershell
cd frontend
D:\Python312\python.exe -X utf8 -m http.server 4173
```

Buka http://localhost:4173, isi URL backend dan API key di layar awal.

## Deploy Vercel

- Import repo, Root Directory = `frontend`
- Framework Preset = Other, tanpa build command, output directory `.`
- Setelah deploy, tambahkan domain Vercel ke `ALLOWED_ORIGINS` backend (opsional; saat ini `*`).
