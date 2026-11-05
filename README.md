# CPE-595-Final-Project
Final course project for CPE-595 Applied Machine Learning

## Machine translation API (English, Spanish, Italian)

[translation_api.ipynb](backend/translation_api.ipynb) contains a FastAPI backend that serves Hugging Face
MarianMT models for every direction between the three languages (`Helsinki-NLP/opus-mt-{en-es,es-en,en-it,it-en,es-it,it-es}`), plus tests and a BLEU/chrF evaluation.

### Setup (Windows PowerShell, Python 3.11+)
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m ipykernel install --user --name cpe595-translation --display-name "CPE595 Translation"
```
Open the notebook, select the **CPE595 Translation** kernel, and Run All. The first run downloads ~2.4 GB of models.
The server starts at `http://127.0.0.1:8000` (interactive docs at `/docs`) in a background thread and keeps
running until the kernel stops or `stop_server()` is called.

### API
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| GET | `/languages` | Supported languages and pairs |
| POST | `/translate` | `{"text": "...", "source": "en", "target": "es"}` or `{"texts": [...], ...}` |

Example response: `{"source": "en", "target": "es", "model": "Helsinki-NLP/opus-mt-en-es", "translation": "Buenos días, amigo mío."}`

Errors: `400` unsupported language pair, `422` invalid input (empty, >2000 chars per text, >32 texts, or both/neither of `text`/`texts`).

### Adding a language
Add the code to `LANGUAGES` and the model for each direction to `MODELS` in the notebook (e.g. `("en", "fr"): "Helsinki-NLP/opus-mt-en-fr"`) and in [backend/app/main.py](backend/app/main.py).

### Deployment
The deployable backend is [backend/app/main.py](backend/app/main.py) (same API as the notebook), packaged by
[backend/Dockerfile](backend/Dockerfile) with runtime-only dependencies in `backend/requirements-prod.txt`.
Plan: backend on **Render** (Docker web service, see [render.yaml](render.yaml)), React/Vite frontend on Render Static Site (or Vercel).

Run locally (from `backend/`): `uvicorn app.main:app --port 8000`, or `docker build -t translation-api backend` then `docker run -p 10000:10000 translation-api`.

Environment variables:
| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated frontend origins allowed by CORS (set to the frontend URL in production) |
| `MAX_LOADED_MODELS` | `0` (unlimited) | Max models kept in RAM; least-recently-used is evicted. `render.yaml` sets `1` |
| `QUANTIZE` | `0` | `1` = int8 dynamic quantization on CPU (about 3x less RAM, slight quality cost). `render.yaml` sets `1` |
| `PRELOAD_MODELS` | `0` | Load all models in the background at startup (needs plenty of RAM) |
| `PORT` | `10000` in Docker | Port uvicorn listens on (Render sets it) |

Steps (Render):
1. Push the repo to GitHub. In Render: **New -> Blueprint**, select the repo; it reads `render.yaml` and builds `backend/Dockerfile` (model files are downloaded into the image at build time).
2. Frontend: create a **Static Site** (root `frontend/`, build `npm run build`, publish `dist`) with env var `VITE_API_URL` set to the backend URL (`https://translation-api-xxxx.onrender.com`).
3. On the backend service, set `ALLOWED_ORIGINS` to the frontend URL.
4. Verify `/health`, `/languages` and a `/translate` call, then translate from the deployed frontend.

Free-tier caveats: 512 MB RAM and a shared fractional CPU, so only one model is resident at a time (switching language pairs reloads a model, a few seconds) and translations are slow.
The service also sleeps after 15 min idle with about a minute to wake. If you see out-of-memory restarts, upgrade the plan (Standard, 2 GB) and raise `MAX_LOADED_MODELS`.
