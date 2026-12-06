# CPE-595-Final-Project
Final course project for CPE-595 Applied Machine Learning

## Deployment Links

**Backend API** - https://cpe-595-final-project.onrender.com
**Frontend** - https://cpe-595-final-project-43ka.onrender.com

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
Add the code to `LANGUAGES` and the model for each direction to `MODELS` in the notebook (e.g. `("en", "fr"): "Helsinki-NLP/opus-mt-en-fr"`) and in [backend/app/main.py](backend/app/main.py). The frontend picks up new languages and pairs automatically from `/languages`.

## Frontend (React + Vite)

[frontend/](frontend) is a React app that calls the API: choose source/target languages (only supported pairs are offered), swap them, translate up to 2000 characters, and copy the result. Requires Node 18+.

```powershell
cd frontend
copy .env.example .env      # VITE_API_URL, defaults to http://127.0.0.1:8000
npm install
npm run dev                 # http://localhost:5173
```
Start the API first (the notebook, or `uvicorn app.main:app` from `backend/`).

Run frontend tests with `npm test` from `frontend/`. The tests mock API responses, so the backend and models are not required.
