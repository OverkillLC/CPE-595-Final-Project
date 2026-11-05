import gc
import logging
import os
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Tuple

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field, model_validator
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

logger = logging.getLogger("translation_api")

MAX_TEXTS_PER_REQUEST = 32
MAX_CHARS_PER_TEXT = 2000
MAX_INPUT_TOKENS = 512

# Comma-separated list of allowed browser origins, e.g. "https://my-app.vercel.app".
# Defaults to "*" for local development.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
PRELOAD_MODELS = os.getenv("PRELOAD_MODELS", "0") == "1"
# Max models kept in memory at once (0 = unlimited). Use 1 on 512 MB hosts such as Render free.
MAX_LOADED_MODELS = int(os.getenv("MAX_LOADED_MODELS", "0"))
# int8 dynamic quantization of Linear layers on CPU: roughly 3x less memory, small quality cost.
QUANTIZE = os.getenv("QUANTIZE", "0") == "1"

LANGUAGES: Dict[str, str] = {"en": "English", "es": "Spanish", "it": "Italian"}

MODELS: Dict[Tuple[str, str], str] = {
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("en", "it"): "Helsinki-NLP/opus-mt-en-it",
    ("it", "en"): "Helsinki-NLP/opus-mt-it-en",
    ("es", "it"): "Helsinki-NLP/opus-mt-es-it",
    ("it", "es"): "Helsinki-NLP/opus-mt-it-es",
}


class UnsupportedPairError(ValueError):
    pass


class Translator:
    """Lazy-loading, thread-safe wrapper around MarianMT translation models."""

    def __init__(self, models: Dict[Tuple[str, str], str], device: Optional[str] = None):
        self.models = models
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded: "OrderedDict[Tuple[str, str], Tuple[AutoTokenizer, AutoModelForSeq2SeqLM]]" = OrderedDict()
        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()

    def supports(self, source: str, target: str) -> bool:
        return (source, target) in self.models

    def _get(self, source: str, target: str):
        pair = (source, target)
        if pair not in self.models:
            raise UnsupportedPairError(f"Unsupported language pair: {source} -> {target}")
        with self._load_lock:
            if pair not in self._loaded:
                name = self.models[pair]
                tokenizer = AutoTokenizer.from_pretrained(name)
                model = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.device).eval()
                if QUANTIZE and self.device == "cpu":
                    model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
                model.generation_config.max_length = None  # we pass max_new_tokens; avoids the conflict warning
                self._loaded[pair] = (tokenizer, model)
                # Evict least-recently-used models to bound memory on small instances.
                while MAX_LOADED_MODELS > 0 and len(self._loaded) > MAX_LOADED_MODELS:
                    self._loaded.popitem(last=False)
                    gc.collect()
            self._loaded.move_to_end(pair)
            return self._loaded[pair]

    def preload(self):
        for source, target in self.models:
            self._get(source, target)

    def download(self):
        """Fetch model files into the HF cache without loading them into memory."""
        for name in self.models.values():
            snapshot_download(name)

    def translate(self, texts: List[str], source: str, target: str, num_beams: int = 4) -> List[str]:
        tokenizer, model = self._get(source, target)
        batch = tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True
        ).to(self.device)
        with self._generate_lock, torch.inference_mode():
            output = model.generate(**batch, num_beams=num_beams, max_new_tokens=MAX_INPUT_TOKENS)
        return tokenizer.batch_decode(output, skip_special_tokens=True)


translator = Translator(MODELS)


class TranslateRequest(BaseModel):
    text: Optional[str] = Field(None, description="A single text to translate")
    texts: Optional[List[str]] = Field(None, description="A batch of texts to translate")
    source: str = Field(..., examples=["en"])
    target: str = Field(..., examples=["es"])

    @model_validator(mode="after")
    def check_texts(self):
        if (self.text is None) == (self.texts is None):
            raise ValueError("Provide exactly one of 'text' or 'texts'")
        items = [self.text] if self.text is not None else self.texts
        if not items or len(items) > MAX_TEXTS_PER_REQUEST:
            raise ValueError(f"Provide between 1 and {MAX_TEXTS_PER_REQUEST} texts")
        for item in items:
            if not item.strip():
                raise ValueError("Texts must not be empty")
            if len(item) > MAX_CHARS_PER_TEXT:
                raise ValueError(f"Each text must be at most {MAX_CHARS_PER_TEXT} characters")
        return self


class TranslateResponse(BaseModel):
    source: str
    target: str
    model: str
    translation: Optional[str] = None
    translations: Optional[List[str]] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    if PRELOAD_MODELS:
        logger.info("Preloading %d models", len(MODELS))
        # Background thread so the server accepts requests (e.g. /health) while models load.
        threading.Thread(target=translator.preload, daemon=True).start()
    yield


app = FastAPI(title="Translation API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "device": translator.device}


@app.get("/languages")
def languages():
    return {
        "languages": [{"code": c, "name": n} for c, n in LANGUAGES.items()],
        "pairs": [{"source": s, "target": t} for s, t in MODELS],
    }


@app.post("/translate", response_model=TranslateResponse, response_model_exclude_none=True)
def translate(req: TranslateRequest):
    if not translator.supports(req.source, req.target):
        raise HTTPException(status_code=400, detail=f"Unsupported language pair: {req.source} -> {req.target}")
    items = [req.text] if req.text is not None else req.texts
    results = translator.translate(items, req.source, req.target)
    model = MODELS[(req.source, req.target)]
    if req.text is not None:
        return TranslateResponse(source=req.source, target=req.target, model=model, translation=results[0])
    return TranslateResponse(source=req.source, target=req.target, model=model, translations=results)
