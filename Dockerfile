FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \ 
    TEXTSLEUTH_MODELS_DIR=/app/models 
    
WORKDIR /app  
 
# CPU build of torch keeps the image around 2 GB instead of 6+.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu 

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[ml,api]"

COPY models ./models

# Download the scorer and the embedder at build time so the container starts fast
# and works offline. Set PRELOAD=0 to skip.
ARG PRELOAD=1
RUN if [ "$PRELOAD" = "1" ]; then python -c "\
import json; m = json.load(open('models/manifest.json')); \
from transformers import AutoModelForCausalLM, AutoTokenizer; \
AutoTokenizer.from_pretrained(m['lm']); AutoModelForCausalLM.from_pretrained(m['lm']); \
from sentence_transformers import SentenceTransformer; SentenceTransformer(m['embedder'])"; fi

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "textsleuth.api:app", "--host", "0.0.0.0", "--port", "8000"]
