'''
Very simple RAG chatbot over one PDF.
Follows the ENG4577 Lecture 2 "minimal exercise flow":
  1. load docs  2. split chunks  3. create embeddings  4. index in FAISS
  5. retrieve top-k and synthesize answer (grounded, with citations)

Usage:
  export OPENAI_API_KEY="sk-..."      # the class key - never hard-code it
  python chatbot.py my_data.pdf
  '''

import sys

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # overlap so sentences aren't cut in half
TOP_K = 4             # how many chunks to give the LLM
EMBED_MODEL = "all-MiniLM-L6-v2"   # small, free, runs on a laptop CPU
LLM_MODEL = "gpt-4o-mini"


# ---- 1. Load the PDF (keep the page number for citations) ----
def load_pdf(path):
    pages = []
    for i, page in enumerate(PdfReader(path).pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if text:
            pages.append({"page": i, "text": text})
    return pages


# ---- 2. Split into overlapping chunks ----
def chunk_pages(pages):
    chunks = []
    for p in pages:
        text, start = p["text"], 0
        while start < len(text):
            chunks.append({"page": p["page"], "text": text[start:start + CHUNK_SIZE]})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ---- 3 + 4. Embed chunks and build a FAISS index ----
def build_index(chunks, embedder):
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])   # inner product = cosine (vectors normalized)
    index.add(np.asarray(vectors, dtype="float32"))
    return index


# ---- 5a. Retrieve the top-k most similar chunks ----
def retrieve(question, index, chunks, embedder, k=TOP_K):
    q = embedder.encode([question], normalize_embeddings=True)
    scores, ids = index.search(np.asarray(q, dtype="float32"), k)
    return [chunks[i] for i in ids[0] if i != -1]


# ---- 5b. Grounded answer: use context only, cite pages, refuse if missing ----
SYSTEM_PROMPT = (
    "You are a helpful assistant that answers ONLY from the provided context. "
    "Cite the page number for each fact like [p. 3]. "
    "If the context does not contain the answer, say: "
    "\"I couldn't find that in the document.\" Do not make things up."
)


def answer(question, context_chunks, history, client):
    context = "\n\n".join(f"[p. {c['page']}] {c['text']}" for c in context_chunks)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-6:]   # last 3 Q&A turns so follow-up questions work
    messages.append({"role": "user",
                     "content": f"Context:\n{context}\n\nQuestion: {question}"})
    reply = client.chat.completions.create(model=LLM_MODEL, messages=messages,
                                           temperature=0.2)
    return reply.choices[0].message.content


def main():
    if len(sys.argv) != 2:
        sys.exit("Usage: python chatbot.py <your_file.pdf>")

    print("Loading and indexing PDF...")
    chunks = chunk_pages(load_pdf(sys.argv[1]))
    if not chunks:
        sys.exit("No text found in the PDF (is it a scanned image?).")
    embedder = SentenceTransformer(EMBED_MODEL)
    index = build_index(chunks, embedder)
    client = OpenAI()   # reads OPENAI_API_KEY from the environment
    print(f"Ready! Indexed {len(chunks)} chunks. Type 'quit' to exit.\n")

    history = []
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit"}:
            break
        if not question:
            continue
        top = retrieve(question, index, chunks, embedder)
        reply = answer(question, top, history, client)
        print(f"\nBot: {reply}\n")
        history += [{"role": "user", "content": question},
                    {"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
