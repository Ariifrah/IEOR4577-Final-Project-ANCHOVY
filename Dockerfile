# RAG chatbot image (same layout as the Lecture 4 lab image).
# CPU only: the LLM runs remotely at OpenAI, so no CUDA / --gpus needed.
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY app/main.py /app/main.py
COPY app/logo.png /app/logo.png
COPY data/data.pdf /app/data.pdf

ENV PORT=8080 PDF_PATH=/app/data.pdf
EXPOSE 8080

CMD ["python3", "/app/main.py"]
