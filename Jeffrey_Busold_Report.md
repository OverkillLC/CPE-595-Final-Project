# A Multilingual Neural Machine Translation Web Application

**Course:** CPE 595 – Applied Machine Learning

**Author:** Jeffrey Busold

**Date:** December 6, 2026

**Repository:** OverkillLC/CPE-595-Final-Project

---

## 1. Introduction

Language barriers make it difficult for people to access information, communicate effectively, and participate in educational, professional, and social environments. As online information becomes increasingly global, users frequently encounter content written in languages they do not understand. Traditional human translation can be accurate but is often too slow or expensive for everyday use.

Machine translation offers a practical solution by using machine learning (ML) to automatically convert text from one language into another. Although existing translation tools have made this process faster and more accessible, they can still struggle with context, idiomatic expressions, and specialized terminology. These inaccuracies can change the intended meaning of a message and reduce the usefulness of translated content.

The goal of this project was to develop a small, deployable web application that demonstrates how machine learning can help address these challenges. The application will allow users to enter text, select a source and target language, and receive an automated translation.

The result is a full-stack translation application that supports **English, Spanish, and Italian in all six directions** (en↔es, en↔it, es↔it). A user opens a web page, picks a source and target language, types up to 2,000 characters, and receives a translation within seconds. Behind the page, a REST API serves open-source Transformer translation models from the Hugging Face ecosystem.

The remainder of this report describes the system approach (Section 2), the AI model (Section 3), the development tools and workflow (Section 4), the expected impact and risks (Section 5), and conclusions (Section 6).

---

## 2. Approach and System Design

### 2.1 Architecture Overview

The application follows a conventional three-tier layout:

```
 Browser (React + Vite SPA)
        │  HTTPS / JSON
        ▼
 FastAPI service (Uvicorn)  ── validation, routing, CORS
        │
        ▼
 Translator (lazy-loaded, LRU-cached MarianMT models, PyTorch)
```

The front end never touches the model. It talks only to a small JSON API, which keeps the model, its dependencies, and its memory requirements isolated on the server. The API in turn delegates all machine-learning work to a single `Translator` class, so swapping a model or adding a language does not change the HTTP contract.

### 2.2 Key Design Decisions

**Pretrained models instead of training.** Training a competitive translation model needs tens of millions of parallel sentences and substantial GPU time. Neither fits a course project. Open pretrained models give state-of-the-art-for-their-size quality at no training cost, which lets the project focus on integration, evaluation, and deployment.

**One model per language direction.** The project uses six specialized models rather than one many-to-many multilingual model. Dedicated bilingual models are small (about 78 million parameters each) and generally strong for their pair, but all six together require about 2.4 GB on disk. This trade-off (higher per-pair quality versus a larger total footprint) is what motivated the lazy-loading and quantization strategies described below.

**Direct Spanish↔Italian models.** Rather than pivoting through English (es→en→it), which compounds errors and doubles latency, the project uses dedicated `opus-mt-es-it` and `opus-mt-it-es` models.

**Registry-driven extensibility.** Supported languages and pairs live in two dictionaries, `LANGUAGES` and `MODELS`. The `/languages` endpoint publishes them, and the front end builds its dropdowns from that response. Adding a new language is therefore a data change, not a code change, on the front end.

### 2.3 Back End

The back end (`backend/app/main.py`) is a FastAPI application with three endpoints:

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness probe; also reports the compute device (CPU or CUDA) |
| GET | `/languages` | Supported languages and translation pairs |
| POST | `/translate` | Translates a single `text` or a batch `texts` |

An example exchange:

```json
POST /translate
{"text": "Good morning, my friend.", "source": "en", "target": "es"}

200 OK
{"source": "en", "target": "es", "model": "Helsinki-NLP/opus-mt-en-es",
 "translation": "Buenos días, amigo mío."}
```

**Input validation.** A Pydantic model enforces the contract before any model code runs: exactly one of `text` or `texts` must be supplied; each text must be non-blank and at most 2,000 characters; a request may contain at most 32 texts; and the language pair must be supported. Unsupported pairs return HTTP 400, and malformed input returns HTTP 422 with a readable message. These limits protect a small server from oversized or abusive requests.

**The `Translator` class.** This class is the heart of the back end and addresses three practical concerns:

- *Lazy loading.* Models are loaded from disk on first use rather than at start-up, so the server becomes healthy quickly and only pays memory for the pairs actually requested.
- *Bounded memory.* An ordered-dictionary LRU cache, controlled by the `MAX_LOADED_MODELS` environment variable, evicts the least recently used model and triggers garbage collection when the limit is exceeded. On the 512 MB deployment target the limit is set to 1.
- *Thread safety.* One lock serializes model loading and another serializes generation, so concurrent requests cannot corrupt model state or load the same model twice.

**Configuration.** Behavior is controlled through environment variables (`ALLOWED_ORIGINS` for CORS, `PRELOAD_MODELS`, `MAX_LOADED_MODELS`, `QUANTIZE`), following twelve-factor practice so the same code runs unchanged on a laptop and in the cloud.

### 2.4 Front End

The front end is a React 18 single-page application built with Vite. Its main design principle is that **the interface should never offer an action the system cannot perform.** The target-language dropdown shows only languages that the selected source supports, and the swap button disables itself if the reverse direction is unavailable. Other features include:

- A live character counter that flags input over the 2,000-character limit and disables submission.
- A swap button that exchanges languages and moves the current translation into the input box for round-trip checks.
- A copy-to-clipboard button with confirmation feedback.
- A loading state that tells the user the first request may take a while because a free-tier server may be waking up.
- Readable error messages: the API client converts HTTP errors, validation failures, timeouts, and network failures into plain-language text instead of raw status codes.
- A built-in fallback language list, so the page still renders if `/languages` is briefly unreachable.
- An About page reachable by URL hash, which preserves the user's in-progress input when navigating away and back.

The API client uses a 180-second timeout, chosen deliberately to accommodate cold starts of a sleeping server plus first-use model loading.

### 2.5 Deployment

Deployment is performed using Render, with several measures to reduce memory usage and improve cold-start performance:

- **Docker image with baked-in weights.** The Dockerfile installs CPU-only PyTorch, then runs a build-time step that *downloads* all six model snapshots into the image without loading them into memory. This avoids multi-gigabyte downloads at runtime, so cold starts only need to load one model from local disk.
- **Int8 dynamic quantization** (`QUANTIZE=1`) shrinks each model's memory footprint, as discussed in Section 3.3.
- **Single-model residency** (`MAX_LOADED_MODELS=1`) guarantees that at most one model is in memory at a time.
- **Single-threaded math** (`OMP_NUM_THREADS=1`) limits CPU thread overhead on the shared instance.
- **Health checks and static hosting.** `/health` is used as the platform health check, and the React front end is built with `npm ci && npm run build` and served as a static site with a rewrite rule for single-page routing. Both services are declared in `render.yaml`, so the whole deployment is reproducible from the repository.

Container hardening is modest but intentional: the service runs as a non-root user, and CORS can be restricted to the front end's origin.

---

## 3. AI Model Details

### 3.1 The Model Family: MarianMT / OPUS-MT

All translation is performed by **MarianMT** models published by the Helsinki-NLP group as `Helsinki-NLP/opus-mt-<src>-<tgt>`. These models were trained with the Marian NMT framework on parallel text from the **OPUS** collection (a large public corpus of translated documents such as parliamentary proceedings, subtitles, and web text) and were converted to the Hugging Face `transformers` format.

The six models used are:

| Direction | Model ID |
|---|---|
| English → Spanish | `Helsinki-NLP/opus-mt-en-es` |
| Spanish → English | `Helsinki-NLP/opus-mt-es-en` |
| English → Italian | `Helsinki-NLP/opus-mt-en-it` |
| Italian → English | `Helsinki-NLP/opus-mt-it-en` |
| Spanish → Italian | `Helsinki-NLP/opus-mt-es-it` |
| Italian → Spanish | `Helsinki-NLP/opus-mt-it-es` |

### 3.2 Architecture

Each model is a **Transformer encoder–decoder (sequence-to-sequence)** network in the style of Vaswani et al. (2017). Inspecting the loaded configuration shows:

- 6 encoder layers and 6 decoder layers
- Hidden (model) dimension of 512 with 8 attention heads
- A shared vocabulary of 65,001 subword tokens
- Approximately **77.9 million parameters**

The *encoder* reads the whole source sentence and builds contextual representations using self-attention. The *decoder* then generates the target sentence one token at a time, attending both to its own previous output and to the encoder's representation of the source. Text is split into **SentencePiece subword units**, which lets a modest vocabulary represent rare words, names, and inflected forms by composing smaller pieces.

### 3.3 Inference Pipeline

For each request the `Translator` performs the following steps:

1. **Tokenize** the input batch with padding and truncation to the model's maximum length.
2. **Generate** with **beam search** (`num_beams=4`) and `max_new_tokens=512`. Beam search keeps the four highest-scoring partial translations at each step instead of greedily committing to one, which improves fluency and accuracy at a modest cost in speed.
3. **Decode** token IDs back to text, dropping special tokens.

All inference runs inside `torch.inference_mode()` to avoid gradient bookkeeping. The code automatically uses a CUDA GPU when one is present and otherwise falls back to CPU, which is what the free-tier deployment uses. Batching multiple texts in one call (the `texts` field) amortizes per-call overhead.

### 3.4 Optimization for Constrained Hardware

Two optimizations let six models share a 512 MB host:

- **Dynamic int8 quantization.** When `QUANTIZE=1` on CPU, PyTorch's `quantize_dynamic` converts each `Linear` layer's weights from 32-bit floats to 8-bit integers, reducing memory roughly threefold, with activations quantized on the fly. The cost is a small, usually minor, quality change.
- **Lazy loading with LRU eviction**, described in Section 2.3.

Together these trade a few seconds of load time on a model switch for the ability to run at all on the free tier.

### 3.5 Evaluation

**Method.** The project's notebook evaluates each direction with two standard metrics, computed with `sacrebleu`:

- **BLEU** measures n-gram overlap between the machine output and a human reference, with a brevity penalty. It is the standard MT metric but is harsh on valid paraphrases.
- **chrF** measures character n-gram F-score and is more forgiving of morphological variation, which matters for Spanish and Italian.

The test set is a small hand-written set of **10 everyday sentences** with human reference translations in all three languages (for example, "Where is the train station?" and "Thank you very much for your help."). I ran the full evaluation on CPU with beam size 4 on the notebook's own test set, once with full-precision (fp32) weights and once with int8 quantization:

| Direction | fp32 BLEU | fp32 chrF | int8 BLEU | int8 chrF |
|---|---:|---:|---:|---:|
| English → Spanish | 76.9 | 84.5 | 81.0 | 91.4 |
| Spanish → English | 64.0 | 77.0 | 60.7 | 75.0 |
| English → Italian | 70.2 | 86.7 | 88.8 | 96.3 |
| Italian → English | 62.5 | 77.5 | 60.7 | 75.9 |
| Spanish → Italian | 62.6 | 80.0 | 77.4 | 85.7 |
| Italian → Spanish | 70.5 | 83.4 | 74.4 | 82.8 |

**Interpretation.** Several observations follow, along with important caveats:

- Scores are high for all pairs, and the systems produce fluent, correct translations of simple sentences. For example, "Where is the train station?" → "¿Dónde está la estación de tren?" and the reverse "Where's the train station?".
- **The scores are inflated and noisy.** With only 10 short, simple sentences, a single word change moves BLEU by many points. These numbers are a *sanity check that the full stack works*, not a benchmark, and they should not be compared with published scores on standard test sets.
- Differences between fp32 and int8 are mixed in sign (int8 is higher on four pairs and lower on two). On a test set this small, that pattern is best explained by sampling noise and by minor changes in beam-search tie-breaking, not by quantization improving quality. The defensible conclusion is that **int8 quantization did not cause a visible quality loss on this sample**, which supports using it for deployment. A larger test set would be needed to measure the true (likely small) cost.
- Reference translations are one of many valid answers. For instance, the model rendered "She works at a hospital in the city" as "She works in a city hospital," which is correct but scores lower under BLEU.
- On this machine, inference for the 10-sentence batch took roughly 2–5 seconds per direction. Quantized inference was not faster in this test, so on this hardware the benefit of quantization is memory, not speed.

A more rigorous evaluation (Section 5.4) would use a public benchmark such as FLORES-200 `devtest` or Tatoeba, report confidence intervals, and add human review.

### 3.6 Limitations of the Model

- **Context and length.** Models translate sentence-sized inputs best. The 512-token generation cap and truncation mean very long passages can be cut off. Paragraph-level context, such as pronoun agreement across sentences, is not modeled.
- **Domain and idiom.** Training data skews toward formal, institutional, and subtitle text. Slang, idioms, technical jargon, and dialects may be mistranslated.
- **No language detection.** The user must choose the source language; wrong input silently produces poor output.
- **Inherited bias.** Models reproduce biases in their training data, including gender defaults when translating from a gender-neutral to a gendered language.
- **No confidence signal.** The API returns a translation but no indication of how reliable it is.

---

## 4. Use of Development Tools

### 4.1 Environment and Workflow

Development began in a **Jupyter notebook** (`backend/translation_api.ipynb`), which served as both a prototype and a living specification. It contains the translator, the FastAPI app (run in a background thread so the notebook stays usable), a smoke test, a suite of API error-handling checks, and the BLEU/chrF evaluation that exercises the full HTTP stack. Once the design stabilized, the code was refactored into a proper Python package (`backend/app/main.py`) with deployment-oriented additions (LRU cache, quantization, preloading, environment-based configuration). This notebook-first workflow made it fast to experiment with models and inspect outputs before committing to a structure.

Work was done in **Visual Studio Code** using a project-local Python **virtual environment** and **Git/GitHub** for version control. The commit history shows a clear progression over roughly a month: initial back end and deployment preparation (November 5), front end and error logging (November 25), then styling, an About page, and tests (December 6).

### 4.2 Technology Stack

| Layer | Tools |
|---|---|
| ML / inference | PyTorch (CPU build), Hugging Face `transformers` and `huggingface_hub`, SentencePiece, SacreMoses |
| API | FastAPI, Uvicorn, Pydantic v2 |
| Evaluation | `sacrebleu` (BLEU, chrF), `requests` |
| Front end | React 18, Vite 5, plain CSS |
| Testing | Notebook API tests, Node's built-in test runner, React Testing Library, jsdom |
| Packaging / deploy | Docker, Render (web service and static site), `render.yaml` |
| Development | VS Code, Jupyter / `ipykernel`, Python venv, Git, GitHub |

### 4.3 Testing Strategy

Testing is layered to catch different kinds of failure:

- **Back-end smoke tests** translate sample sentences in every direction and confirm that the models load and produce sensible output.
- **Back-end API tests** send seven deliberately bad requests (unsupported pair, same-language request, missing text, both `text` and `texts`, blank text, text over 2,000 characters, more than 32 texts) and assert the exact expected status codes (400 or 422).
- **Front-end tests** (7 tests, `npm test`) run the real React components in a simulated browser (jsdom) with mocked API responses. They cover the translate-and-swap flow, the 2,000-character boundary, supported-pair filtering, API error display, the loading state with copy-to-clipboard, About-page navigation that preserves input, and conversion of validation and network errors into readable messages. Because the API is mocked, these tests run in seconds without any model or server.
- **Quality evaluation** (Section 3.5) acts as a regression check: if a model or setting changes, BLEU and chrF show whether translation quality moved.

### 4.4 Lessons Learned

- **Memory, not accuracy, was the binding constraint.** The free-tier 512 MB limit shaped the design more than model quality did. Quantization, LRU eviction, and baking weights into the image were all responses to it.
- **Cold-start behavior is a user-experience problem.** A sleeping free-tier server plus lazy model loading can make a first request slow. The long client timeout and explicit "the server may be waking up" message turn an apparent failure into an understandable wait.
- **Validate at the boundary.** Strict request validation made the API predictable and made the error-handling tests straightforward to write.
- **Notebook first, package second.** Prototyping in a notebook was efficient, but a notebook is not a deployable artifact. Keeping the notebook and `main.py` in sync is a maintenance cost (the README notes both must be updated when adding a language), and a future improvement would be to have the notebook import the package.
- **Small evaluation sets mislead.** The mixed fp32/int8 results are a concrete reminder that metrics on 10 sentences are weak evidence.

---

## 5. Expected Impact

### 5.1 Practical Value

The application provides free, immediate translation between three widely spoken European languages. Likely users include language learners checking their understanding, travelers, and small organizations or families who need a quick translation without a paid subscription. Because the models are open and run on commodity hardware, the same system can be self-hosted so that text never leaves an organization's infrastructure. This is a meaningful privacy advantage over cloud translation APIs for sensitive but non-critical content.

### 5.2 Educational and Technical Value

The project is a compact end-to-end example of applied machine learning: choosing a pretrained model, wrapping it in a production-style API, evaluating it with standard metrics, optimizing it for limited hardware, testing it at multiple layers, and deploying it reproducibly. It demonstrates that modern NMT is accessible to a single developer, and its registry-driven design shows how such a system can grow. Adding a language such as French requires adding one entry per direction and nothing else on the front end.

### 5.3 Risks and Responsible Use

- **Mistranslation in high-stakes settings.** Output should not be relied upon for medical, legal, or safety-critical communication without human review. The interface should eventually carry a visible disclaimer.
- **Bias and fairness.** The models can encode gender and cultural biases from their training data.
- **Abuse and availability.** The public API currently has no authentication or rate limiting, and its default CORS policy is permissive (`*`) for local development. Production deployments should restrict `ALLOWED_ORIGINS` and add rate limits to prevent abuse of limited compute.
- **Privacy in hosting.** Self-hosting avoids third-party exposure, but the service should still avoid logging user text and should document its data handling.

### 5.4 Future Work

1. **Stronger evaluation:** run FLORES-200 or Tatoeba benchmarks, report confidence intervals, and compare fp32 versus int8 on a statistically meaningful sample, supplemented by human review.
2. **More languages** via additional `opus-mt` models, or a single multilingual model (for example, NLLB or M2M-100) to cut the per-pair memory cost.
3. **Automatic language detection** to remove the need to pick a source language.
4. **Long-text handling:** sentence segmentation and chunking so documents, not just short passages, can be translated.
5. **Document and file translation,** plus domain adaptation by fine-tuning on specialized text.
6. **Operational hardening:** authentication, rate limiting, response caching for repeated phrases, structured logging, and GPU hosting for lower latency.
7. **Unify the notebook and package** so there is a single source of truth for the translator and API.

---

## 6. Conclusion

This project delivers a working, deployed, and tested multilingual translation application built on open pretrained Transformer models. The approach (pretrained MarianMT models behind a validated FastAPI service, consumed by a React interface that exposes only supported actions) kept the focus on engineering quality rather than training. The model details show a compact, well-understood encoder–decoder architecture of about 78 million parameters per direction that produces fluent translations on everyday sentences, with int8 quantization and LRU model caching making it fit a 512 MB host. The evaluation, though small, confirms that the full stack works end to end and that quantization did not visibly hurt quality, while also illustrating why larger benchmarks are needed for firm conclusions.

The main lessons are that deployment constraints can matter more than raw model quality, that clear validation and error messages make a machine-learning service dependable for real users, and that layered testing and honest evaluation are as important as the model itself. With broader benchmarking, more languages, and operational hardening, the system could grow from a course demonstration into a practical, privacy-friendly translation tool.

---

## References

1. Vaswani, A., et al. (2017). *Attention Is All You Need.* Advances in Neural Information Processing Systems 30.
2. Junczys-Dowmunt, M., et al. (2018). *Marian: Fast Neural Machine Translation in C++.* Proceedings of ACL 2018, System Demonstrations.
3. Tiedemann, J., & Thottingal, S. (2020). *OPUS-MT – Building open translation services for the World.* Proceedings of EAMT 2020.
4. Papineni, K., et al. (2002). *BLEU: a Method for Automatic Evaluation of Machine Translation.* ACL 2002.
5. Popović, M. (2015). *chrF: character n-gram F-score for automatic MT evaluation.* Proceedings of WMT 2015.
6. Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores.* Proceedings of WMT 2018 (sacreBLEU).
7. Kudo, T., & Richardson, J. (2018). *SentencePiece: A simple and language independent subword tokenizer and detokenizer.* EMNLP 2018.
8. Hugging Face model cards: `Helsinki-NLP/opus-mt-en-es`, `-es-en`, `-en-it`, `-it-en`, `-es-it`, `-it-es` (huggingface.co).
9. FastAPI, React, Vite, PyTorch, and Render documentation.

## Appendix A: Running the Project

**Back end** (from the repository root; Windows PowerShell, Python 3.11+):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\python -m uvicorn app.main:app
```

Interactive API documentation is served at `http://127.0.0.1:8000/docs`.

**Front end** (Node 18+):

```powershell
cd frontend
copy .env.example .env
npm install
npm run dev      # http://localhost:5173
npm test         # runs the 7 front-end tests
```

## Appendix B: Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | `*` | Comma-separated list of allowed browser origins (CORS) |
| `PRELOAD_MODELS` | `0` | Load all models in a background thread at start-up |
| `MAX_LOADED_MODELS` | `0` (unlimited) | Maximum models kept in memory; `1` on 512 MB hosts |
| `QUANTIZE` | `0` | Enable int8 dynamic quantization on CPU |
| `VITE_API_URL` | `http://127.0.0.1:8000` | API base URL used by the front end |
