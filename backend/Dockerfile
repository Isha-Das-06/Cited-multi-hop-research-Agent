FROM python:3.11-slim

WORKDIR /app

# CPU-only torch first so sentence-transformers doesn't pull the CUDA build (~6GB)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# model weights (embedder + reranker) are downloaded on first use into HF_HOME;
# mount a volume here so restarts don't re-download
ENV HF_HOME=/models

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
