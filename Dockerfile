# CPU image by default. For an NVIDIA GPU build with:
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu130 -t florify:gpu .
# and run with: docker run --gpus all -e FLORIFY_DEVICE=cuda -p 8000:8000 florify:gpu
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    FLORIFY_DEVICE=cpu \
    FLORIFY_MEANING=off

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url ${TORCH_INDEX} -r requirements.txt

# Fetch the sentence encoder at build time so the container starts without network access.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='MoritzLaurer/deberta-v3-base-zeroshot-v2.0')"
ENV HF_HUB_OFFLINE=1

COPY src/ src/
COPY data/raw/manual/ data/raw/manual/
COPY app.py .
COPY web/ web/
COPY models/ models/

RUN useradd --create-home florify && chown -R florify /app
USER florify
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
