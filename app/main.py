"""
Simple RAG chatbot web app (stdlib HTTP server, like Lab 4's main.py).

  GET  /         -> chat web page
  GET  /healthz  -> {"status": "ok"}
  POST /chat     -> {"question": "...", "history": [...]}  ->  {"answer": "..."}
  POST /predict  -> {"text": "..."}  ->  {"answer": "..."}   (same as Lab 4's curl test)

RAG flow (Lecture 2): load PDF -> chunk -> embed -> FAISS index -> retrieve top-k -> LLM answer
Needs env var OPENAI_API_KEY (passed in at `docker run`, never baked into the image).
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader

PDF_PATH = os.environ.get("PDF_PATH", "data/data.pdf")
PORT = int(os.environ.get("PORT", "8080"))
CHUNK_SIZE, CHUNK_OVERLAP, TOP_K = 800, 150, 4
EMBED_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

client = OpenAI()  # reads OPENAI_API_KEY


# ---- 1. load PDF + 2. chunk ----
def load_chunks(path):
    text = " ".join(" ".join((p.extract_text() or "").split()) for p in PdfReader(path).pages)
    step = CHUNK_SIZE - CHUNK_OVERLAP
    return [text[i:i + CHUNK_SIZE] for i in range(0, len(text), step) if text[i:i + CHUNK_SIZE].strip()]


# ---- 3. embed ----
def embed(texts):
    vectors = []
    for i in range(0, len(texts), 100):  # send in batches
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 100])
        vectors += [d.embedding for d in resp.data]
    v = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(v)  # so inner product = cosine similarity
    return v


# ---- 4. build FAISS index once, at startup ----
print(f"Indexing {PDF_PATH} ...", flush=True)
CHUNKS = load_chunks(PDF_PATH)
if not CHUNKS:
    raise SystemExit("No text found in the PDF (is it a scanned image?)")
VECTORS = embed(CHUNKS)
INDEX = faiss.IndexFlatIP(VECTORS.shape[1])
INDEX.add(VECTORS)
print(f"Indexed {len(CHUNKS)} chunks.", flush=True)

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer ONLY using the provided context. "
    "If the context does not contain the answer, say "
    "\"I couldn't find that in the document.\" Do not make things up."
)


# ---- 5. retrieve top-k + generate grounded answer ----
def ask(question, history):
    _, ids = INDEX.search(embed([question]), TOP_K)
    context = "\n\n".join(CHUNKS[i] for i in ids[0] if i != -1)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += history[-6:]  # last 3 turns so follow-ups work
    messages.append({"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"})
    reply = client.chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0.2)
    return reply.choices[0].message.content


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>PDF Chatbot</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px}
 #log{border:1px solid #ddd;border-radius:8px;height:60vh;overflow-y:auto;padding:12px}
 .u{text-align:right;margin:8px 0}.b{margin:8px 0;white-space:pre-wrap}
 .u span{background:#2563eb;color:#fff;padding:8px 12px;border-radius:12px;display:inline-block}
 .b span{background:#f1f1f1;padding:8px 12px;border-radius:12px;display:inline-block}
 form{display:flex;gap:8px;margin-top:12px}input{flex:1;padding:10px;font-size:16px}
 button{padding:10px 16px;font-size:16px}
</style></head><body>
<h2>Ask my PDF</h2><div id="log"></div>
<form id="f"><input id="q" placeholder="Ask a question..." autocomplete="off"><button>Send</button></form>
<script>
const log=document.getElementById('log'),q=document.getElementById('q');let history=[];
function add(cls,text){const d=document.createElement('div');d.className=cls;
 const s=document.createElement('span');s.textContent=text;d.appendChild(s);log.appendChild(d);
 log.scrollTop=log.scrollHeight;return s;}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const question=q.value.trim();
 if(!question)return;q.value='';add('u',question);const s=add('b','...');
 try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question,history})});const j=await r.json();
   s.textContent=j.answer||j.error;
   history.push({role:'user',content:question},{role:'assistant',content:j.answer||''});
 }catch(err){s.textContent='Error: '+err;}};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/healthz":
            self._send(200, {"status": "ok"})
        elif self.path == "/":
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/chat", "/predict"):
            return self._send(404, {"error": "not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            question = str(body.get("question") or body.get("text") or "").strip()
            if not question:
                return self._send(400, {"error": "question is required"})
            self._send(200, {"answer": ask(question, body.get("history", []))})
        except Exception as e:  # keep the server alive on bad requests / API errors
            self._send(500, {"error": str(e)})


if __name__ == "__main__":
    print(f"Listening on 0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
