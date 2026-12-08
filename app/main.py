"""
Simple RAG chatbot web app.

  GET  /         -> chat web page (ALFRED)
  GET  /logo.png -> ALFRED logo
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


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>ALFRED - Plan your future today</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="/logo.png">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap" rel="stylesheet">
<style>
 :root{--green:#c3e2d0;--blue:#5b8def;--grey:#9e9e9e;--text:#555;--bg:#f7f8fa}
 *{box-sizing:border-box}
 html,body{margin:0;height:100%}
 body{font-family:'Roboto',system-ui,sans-serif;background:var(--bg);color:var(--text);
      display:flex;flex-direction:column;padding:16px 24px 24px}

 /* ---- header: logo + title + subtitle ---- */
 header{position:relative;text-align:center;padding:4px 0 28px}
 .logo{position:absolute;left:0;top:0;width:76px;height:76px;background:#fff;
       border:1px solid #777;border-radius:12px;padding:6px}
 .logo img{width:100%;height:100%;object-fit:contain}
 h1{margin:6px 0 0;font-size:40px;font-weight:700;color:var(--text);letter-spacing:.5px}
 .tagline{margin:22px 0 0;font-size:26px;font-weight:400}

 /* ---- two panels ---- */
 main{flex:1;display:grid;grid-template-columns:minmax(320px,420px) 1fr;gap:16px;min-height:0}

 /* left: phone-style chat */
 .phone{background:var(--green);border-radius:40px;padding:12px;
        box-shadow:0 2px 6px rgba(0,0,0,.25);display:flex;min-height:420px}
 .screen{flex:1;background:#fff;border-radius:30px;display:flex;flex-direction:column;
         overflow:hidden;min-height:0}
 #log{flex:1;overflow-y:auto;padding:28px 18px 12px;display:flex;flex-direction:column;gap:14px}
 .msg{max-width:80%;padding:9px 14px;border-radius:6px;color:#fff;font-size:18px;
      line-height:1.35;white-space:pre-wrap;word-wrap:break-word}
 .u{align-self:flex-end;background:var(--blue)}
 .b{align-self:flex-start;background:var(--grey)}
 .typing{opacity:.7;font-style:italic}

 /* iPhone-style keyboard / composer */
 .composer{background:#fff;border-radius:30px;box-shadow:0 -1px 6px rgba(0,0,0,.25);
           padding:16px 14px 20px;display:flex;gap:10px;align-items:center}
 .composer input{flex:1;border:1px solid #d0d0d0;border-radius:22px;padding:11px 16px;
                 font:inherit;font-size:17px;color:#222;outline:none;background:#f9f9f9}
 .composer input:focus{border-color:var(--blue);background:#fff}
 .composer button{width:40px;height:40px;border:none;border-radius:50%;background:var(--blue);
                  color:#fff;font-size:20px;cursor:pointer;flex-shrink:0;line-height:1}
 .composer button:disabled{background:#b8c9f3;cursor:default}

 /* right: green panel (add your own content here) */
 .panel{background:var(--green);border-radius:40px;box-shadow:0 2px 6px rgba(0,0,0,.25);
        padding:28px}

 /* phones / narrow screens: stack the panels */
 @media (max-width:800px){
   body{padding:12px}
   .logo{width:56px;height:56px}
   h1{font-size:32px}.tagline{font-size:20px;margin-top:14px}
   main{grid-template-columns:1fr}
   .phone{height:75vh}
   .panel{min-height:200px}
 }
</style></head><body>

<header>
  <div class="logo"><img src="/logo.png" alt="ALFRED logo"></div>
  <h1>ALFRED</h1>
  <p class="tagline">Plan your future today</p>
</header>

<main>
  <section class="phone">
    <div class="screen">
      <div id="log"></div>
      <form class="composer" id="f">
        <input id="q" placeholder="Message ALFRED" autocomplete="off">
        <button id="send" aria-label="Send">&#8593;</button>
      </form>
    </div>
  </section>

  <section class="panel">
    <!-- Right panel: empty for now. Put your own content here. -->
  </section>
</main>

<script>
const log=document.getElementById('log'),q=document.getElementById('q'),
      send=document.getElementById('send');let history=[];
function add(cls,text){const d=document.createElement('div');d.className='msg '+cls;
 d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const question=q.value.trim();
 if(!question)return;q.value='';add('u',question);const s=add('b typing','ALFRED is typing...');
 send.disabled=true;
 try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question,history})});const j=await r.json();
   s.className='msg b';s.textContent=j.answer||j.error;
   history.push({role:'user',content:question},{role:'assistant',content:j.answer||''});
 }catch(err){s.className='msg b';s.textContent='Error: '+err;}
 send.disabled=false;q.focus();log.scrollTop=log.scrollHeight;};
</script></body></html>"""

# ALFRED logo: app/logo.png (next to this file) - served at /logo.png
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
with open(LOGO_PATH, "rb") as f:
    LOGO_PNG = f.read()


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
        elif self.path == "/logo.png":
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(LOGO_PNG)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(LOGO_PNG)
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
