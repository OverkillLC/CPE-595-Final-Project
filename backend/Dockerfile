FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=10000

RUN useradd -m -u 1000 user
USER user
WORKDIR /home/user/app
ENV PATH=/home/user/.local/bin:$PATH

COPY --chown=user backend/requirements-prod.txt .
RUN pip install --user --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-prod.txt

COPY --chown=user backend/app/ app/

# Bake model files into the image (download only; nothing is loaded into RAM at build time).
RUN python -c "from app.main import translator; translator.download()"

# Render injects $PORT (default 10000).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
