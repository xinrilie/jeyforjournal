# Jejak Frontend (PWA)

Static PWA vanilla JS untuk backend Jejak. Tanpa build step.

## Jalankan lokal

```powershell
cd frontend
D:\Python312\python.exe -X utf8 -m http.server 4173
```

Buka http://localhost:4173, isi URL backend dan API key di layar awal.

## Deploy Vercel

Produksi: <https://jejak-jey-88cd.vercel.app> (project `jejak`, tim `jey-88cd`).

- Import repo `xinrilie/jeyforjournal`, Root Directory = `frontend`
- Framework Preset = Other, tanpa build command / output directory
- Tiap push ke `main` yang mengubah `frontend/` otomatis deploy ulang
- CORS backend saat ini `ALLOWED_ORIGINS=*`, jadi tidak perlu ubah env
