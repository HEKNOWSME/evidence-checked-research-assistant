FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    MODEL_DIR=/app/models \
    DATA_DIR=/app/data

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .

# Download the embedding model at build time so the first question is not slow.
RUN python -c "from ra.retrieval.embedder import FastEmbedder; FastEmbedder.shared().embed(['warm up'])"

# Keys come from the environment at run time (see .env.example), never from the image.
ENV LLM_PROFILE=demo
EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
