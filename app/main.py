"""
Simple RAG chatbot web app (stdlib HTTP server, following what we did in Lab 4's main.py).

  GET  /         -> chat web page (ALFRED)
  GET  /logo.png -> ALFRED logo
  GET  /healthz  -> {"status": "ok"}
  POST /chat     -> {"question": "...", "history": [...]}  ->  {"answer": "..."}
  POST /predict  -> {"text": "..."}  ->  {"answer": "..."}   (same as Lab 4's curl test)
  Projection questions ("$100/month for 10 years...") also return {"projection": {...}},
  which the page draws as a chart in the right panel.

RAG flow: load PDF -> chunk -> embed -> FAISS index -> retrieve top-k -> LLM answer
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


# ---- 6. investment projections (shown as a chart in the right panel) ----
# Portfolio mixes come from the guide in data.pdf ("Hypothetical Portfolio Models Based on
# Risk Tolerance", Charles Schwab). Asset-class returns are ASSUMPTIONS: stocks ~10%/yr
# (the PDF's long-term historical figure), bonds ~4%, cash ~2%. Change them here if you like.
ASSET_RETURNS = {"stocks": 0.10, "bonds": 0.04, "cash": 0.02}
PORTFOLIOS = {
    "conservative": {"stocks": 0.50, "bonds": 0.30, "cash": 0.20},
    "moderate":     {"stocks": 0.60, "bonds": 0.30, "cash": 0.10},
    "aggressive":   {"stocks": 0.80, "bonds": 0.15, "cash": 0.05},
}
PROJECTION_WORDS = ("grow", "projection", "project", "invest", "per month", "monthly",
                    "a month", "/month", "retire", "save", "worth", "end up", "after")

EXTRACT_PROMPT = (
    "Decide if the user is asking for a projection of how much money an investment could grow to "
    "over time. Reply ONLY with JSON: "
    '{"is_projection": true/false, "monthly": number or null, "initial": number or null, '
    '"years": number or null, "risk": "conservative" | "moderate" | "aggressive" | null}. '
    "monthly = amount added each month, initial = one-time starting amount. "
    "Map words to risk: 'comfortable taking risks', 'high risk', 'aggressive' -> aggressive; "
    "'some risk', 'balanced', 'medium' -> moderate; 'safe', 'low risk', 'careful' -> conservative."
)


def annual_return(risk):
    return sum(w * ASSET_RETURNS[a] for a, w in PORTFOLIOS[risk].items())


def grow(monthly, initial, years, rate):
    """Balance at the end of each year, compounding monthly, deposits at month end."""
    balance, out = initial, [round(initial, 2)]
    for _ in range(years):
        for _ in range(12):
            balance = balance * (1 + rate / 12) + monthly
        out.append(round(balance, 2))
    return out


def extract_projection(question):
    """Ask the LLM to pull the numbers out of the question. Returns a dict or None."""
    q = question.lower()
    if not any(ch.isdigit() for ch in q) or not any(w in q for w in PROJECTION_WORDS):
        return None  # cheap filter: skip the extra LLM call for ordinary questions
    reply = client.chat.completions.create(
        model=LLM_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": EXTRACT_PROMPT},
                  {"role": "user", "content": question}])
    try:
        p = json.loads(reply.choices[0].message.content)
    except (ValueError, TypeError):
        return None
    if not p.get("is_projection"):
        return None
    return p


def build_projection(p):
    monthly = max(0.0, min(float(p.get("monthly") or 0), 1_000_000))
    initial = max(0.0, min(float(p.get("initial") or 0), 100_000_000))
    if monthly == 0 and initial == 0:
        return None, ("Happy to project that! How much would you like to invest per month "
                      "(or as a one-time amount), and for how many years?")
    years = int(max(1, min(float(p.get("years") or 10), 50)))
    risk = p.get("risk") if p.get("risk") in PORTFOLIOS else "moderate"

    series = {r: grow(monthly, initial, years, annual_return(r)) for r in PORTFOLIOS}
    contributed = [round(initial + monthly * 12 * y, 2) for y in range(years + 1)]
    final, paid = series[risk][-1], contributed[-1]
    mix = PORTFOLIOS[risk]

    answer = (
        f"If you invest ${monthly:,.0f} per month"
        + (f" plus ${initial:,.0f} up front" if initial else "")
        + f" for {years} years in {'an' if risk[0] in 'aeiou' else 'a'} {risk} mix "
        f"({mix['stocks']:.0%} stocks, {mix['bonds']:.0%} bonds, {mix['cash']:.0%} cash), "
        f"you'd put in ${paid:,.0f} and could end up with about ${final:,.0f}, "
        f"assuming an average return of {annual_return(risk):.1%} a year. "
        "The chart compares all three risk levels.\n\n"
        "Returns are never guaranteed: markets go up and down, and a riskier mix "
        "can lose more in bad years. This is an estimate, not financial advice."
    )
    projection = {
        "years": list(range(years + 1)), "risk": risk, "monthly": monthly, "initial": initial,
        "series": series, "contributed": contributed,
        "rates": {r: round(annual_return(r), 4) for r in PORTFOLIOS},
        "final": final, "paid": paid,
    }
    return projection, answer


def respond(question, history):
    """Projection questions -> numbers + chart. Everything else -> normal RAG answer."""
    p = extract_projection(question)
    if p:
        projection, answer = build_projection(p)
        return {"answer": answer, "projection": projection}
    return {"answer": ask(question, history)}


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

 /* right: green panel with the projection chart */
 .panel{background:var(--green);border-radius:40px;box-shadow:0 2px 6px rgba(0,0,0,.25);
        padding:28px;display:flex;flex-direction:column;min-height:0}
 .panel h2{margin:0 0 4px;font-size:22px;font-weight:500;color:#2f4a3c}
 .panel .sub{margin:0 0 16px;font-size:15px;color:#4d6a5b}
 .empty{flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center;
        text-align:center;color:#4d6a5b;gap:14px}
 .empty p{margin:0;font-size:17px;max-width:440px}
 .chip{background:#fff;border:none;border-radius:18px;padding:10px 16px;font:inherit;font-size:15px;
       color:#2f4a3c;cursor:pointer;box-shadow:0 1px 3px rgba(0,0,0,.15);max-width:480px}
 .chip:hover{background:#f2faf5}
 .stats{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:14px}
 .stat{background:#fff;border-radius:16px;padding:10px 14px}
 .stat .k{font-size:13px;color:#6b7f74}.stat .v{font-size:22px;font-weight:700;color:#2f4a3c}
 .chartbox{flex:1;background:#fff;border-radius:24px;padding:14px;position:relative;min-height:240px}
 .note{margin:10px 0 0;font-size:12px;color:#4d6a5b}
 #result{display:none;flex:1;flex-direction:column;min-height:0}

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
    <h2>Your investment projection</h2>
    <p class="sub" id="sub">See how your money could grow over time.</p>

    <div class="empty" id="empty">
      <p>Ask ALFRED a &ldquo;what if&rdquo; question with an amount, a time period and how much risk
         you're comfortable with. Try:</p>
      <button class="chip" data-q="I can invest $100 per month, and I am comfortable taking risks. Show me how much my investment could grow over a 10-year period.">
        I can invest $100 per month and I'm comfortable taking risks. How much could it grow in 10 years?</button>
      <button class="chip" data-q="I have $5,000 to start and can add $200 a month. I prefer low risk. What could I have after 20 years?">
        $5,000 to start + $200/month, low risk, 20 years?</button>
    </div>

    <div id="result">
      <div class="stats">
        <div class="stat"><div class="k">You put in</div><div class="v" id="paid"></div></div>
        <div class="stat"><div class="k">Could grow to</div><div class="v" id="final"></div></div>
        <div class="stat"><div class="k">Growth</div><div class="v" id="gain"></div></div>
      </div>
      <div class="chartbox"><canvas id="chart"></canvas></div>
      <p class="note">Estimate only, using assumed average yearly returns (stocks 10%, bonds 4%, cash 2%)
         and the risk mixes from ALFRED's investing guides. Real returns vary year to year and are not
         guaranteed. Not financial advice.</p>
    </div>
  </section>
</main>

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.js"></script>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),
      send=document.getElementById('send');let history=[];
function add(cls,text){const d=document.createElement('div');d.className='msg '+cls;
 d.textContent=text;log.appendChild(d);log.scrollTop=log.scrollHeight;return d;}

// ---- projection chart (right panel) ----
let chart=null;
const money=v=>'$'+Math.round(v).toLocaleString('en-US');
const COLORS={aggressive:'#5b8def',moderate:'#2e9e6a',conservative:'#e0a33a'};
const cap=s=>s[0].toUpperCase()+s.slice(1);
function showProjection(p){
 document.getElementById('empty').style.display='none';
 document.getElementById('result').style.display='flex';
 document.getElementById('sub').textContent=money(p.monthly)+'/month'
   +(p.initial?' + '+money(p.initial)+' to start':'')+' for '+(p.years.length-1)+' years · '+cap(p.risk)+' mix';
 document.getElementById('paid').textContent=money(p.paid);
 document.getElementById('final').textContent=money(p.final);
 document.getElementById('gain').textContent='+'+money(p.final-p.paid);
 const sets=['aggressive','moderate','conservative'].map(r=>({
   label:cap(r)+' ('+(p.rates[r]*100).toFixed(1)+'%/yr)'+(r===p.risk?' ← you':''),
   data:p.series[r],borderColor:COLORS[r],backgroundColor:COLORS[r],
   borderWidth:r===p.risk?4:2,borderDash:r===p.risk?[]:[6,4],pointRadius:r===p.risk?3:0,tension:.25}));
 sets.push({label:'Money you put in',data:p.contributed,borderColor:'#9e9e9e',
   backgroundColor:'rgba(158,158,158,.15)',fill:true,borderWidth:2,pointRadius:0});
 if(chart)chart.destroy();
 if(!window.Chart){document.querySelector('.chartbox').textContent='Chart library could not load.';return;}
 chart=new Chart(document.getElementById('chart'),{type:'line',
   data:{labels:p.years.map(y=>'Year '+y),datasets:sets},
   options:{responsive:true,maintainAspectRatio:false,interaction:{mode:'index',intersect:false},
     plugins:{legend:{position:'bottom',labels:{font:{family:'Roboto'}}},
       tooltip:{callbacks:{label:c=>c.dataset.label.replace(' ← you','')+': '+money(c.parsed.y)}}},
     scales:{y:{ticks:{callback:v=>money(v)}},x:{grid:{display:false}}}}});
}

async function sendQuestion(question){
 if(!question)return;add('u',question);const s=add('b typing','ALFRED is typing...');
 send.disabled=true;
 try{const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({question,history})});const j=await r.json();
   s.className='msg b';s.textContent=j.answer||j.error;
   if(j.projection)showProjection(j.projection);
   history.push({role:'user',content:question},{role:'assistant',content:j.answer||''});
 }catch(err){s.className='msg b';s.textContent='Error: '+err;}
 send.disabled=false;q.focus();log.scrollTop=log.scrollHeight;}

document.getElementById('f').onsubmit=e=>{e.preventDefault();const v=q.value.trim();q.value='';sendQuestion(v);};
document.querySelectorAll('.chip').forEach(b=>b.onclick=()=>sendQuestion(b.dataset.q));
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
            self._send(200, respond(question, body.get("history", [])))
        except Exception as e:  # keep the server alive on bad requests / API errors
            self._send(500, {"error": str(e)})


if __name__ == "__main__":
    print(f"Listening on 0.0.0.0:{PORT}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", PORT), Handler).serve_forever()
