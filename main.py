from __future__ import annotations
import os, re, hashlib, logging
from typing import List, Dict, Any, Optional, Set
from urllib.parse import urljoin
import httpx
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from dotenv import load_dotenv
from openai import OpenAI
from data_loader import embed_texts
from vector_db import QdrantStorage
import inngest, inngest.fast_api
from inngest.experimental import ai

load_dotenv()

MESSAGES_API_BASE = os.getenv(
    "MESSAGES_API_BASE",
    "http://november7-730026606190.europe-west1.run.app",
).rstrip("/")


_raw_endpoint = os.getenv("MESSAGES_ENDPOINT", "/messages")
if not _raw_endpoint.startswith("/"): _raw_endpoint = "/" + _raw_endpoint
if not _raw_endpoint.endswith("/"):   _raw_endpoint += "/"
MESSAGES_ENDPOINT = _raw_endpoint

MESSAGES_URL = f"{MESSAGES_API_BASE}{MESSAGES_ENDPOINT}"

TOP_K_DEFAULT = int(os.getenv("TOP_K", "10"))
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY") or ""

openai_client = OpenAI(api_key=OPENAI_API_KEY)
store = QdrantStorage()  

KNOWN_MEMBERS: Set[str] = set()

# Inngest
inngest_cl = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("unicorn"),
    is_production=False,
    serializer=inngest.PydanticSerializer(),
)

def _safe_get(d: dict, *keys, default=None):
    for k in keys:
        if isinstance(d, dict) and d.get(k) is not None:
            return d[k]
    return default

def normalize_quotes(text: str) -> str:
    return (text or "").replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")

def _extract_name(m: dict) -> str:
    who = _safe_get(m, "user_name", "member", "name", "from", "sender", "user")
    if isinstance(who, dict):
        who = _safe_get(who, "name", "fullName", default=None)
    if not who:
        txt = _safe_get(m, "message", "text", "content", default="") or ""
        lead = re.match(r"^([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s*:\s+", txt.strip())
        if lead: who = lead.group(1)
    return str(who or "").strip()

def _extract_text(m: dict) -> str:
    return str(_safe_get(m, "message", "text", "content", default="") or "").strip()

def _extract_date(m: dict) -> str:
    return str(_safe_get(m, "timestamp", "date", "created_at", default="") or "").strip()

def _extract_source(m: dict) -> str:
    return str(_safe_get(m, "source", "Source", default="messages_api"))

def _stable_id(m: dict) -> str:
    mid = _safe_get(m, "id", "message_id", default=None)
    if mid: return str(mid)
    basis = f"{_extract_name(m)}|{_extract_date(m)}|{_extract_text(m)}"
    return hashlib.sha1(basis.encode("utf-8")).hexdigest()

def fetch_messages(timeout: float = 20.0) -> List[Dict[str, Any]]:
    with httpx.Client(timeout=timeout, follow_redirects=True) as h:
        r = h.get(MESSAGES_URL)
        r.raise_for_status()
        data = r.json()
    if isinstance(data, list): return data
    if isinstance(data, dict):
        for k in ("messages", "data", "items", "results"):
            if isinstance(data.get(k), list): return data[k]
        return [data]
    return []

def extract_member_from_question(q: str) -> Optional[str]:
    # capture 1–2 capitalized tokens: "Layla" or "Layla Kawaguchi"
    tokens = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", q)
    if not tokens: return None
    cap = tokens[-1]
    # expand "Layla" -> "Layla Kawaguchi" if we know exactly one match
    if " " not in cap:
        matches = [m for m in KNOWN_MEMBERS if m.startswith(cap + " ")]
        if len(matches) == 1: return matches[0]
    
    return cap

def ingest_messages_once() -> Dict[str, Any]:
    rows = fetch_messages()
    if not rows:
        return {"ingested": 0, "error": "No rows returned from source."}

    ids, docs, payloads = [], [], []
    members: Set[str] = set()

    for m in rows:
        mid = _stable_id(m)
        name = _extract_name(m)
        date = _extract_date(m)
        text = _extract_text(m)
        if not (name or text): 
            continue

        ids.append(mid)
        # doc string is what we embed (kept same as your approach)
        docs.append(f"Member: {name}\nDate: {date}\nMessage: {text}")
        payloads.append(
            {
                "message_id": mid,
                "member": name,
                "date": date,     
                "text": text,
                "source": _extract_source(m),
            }
        )
        if name: members.add(name)

    if not ids:
        return {"ingested": 0, "error": "Nothing to index after cleaning."}

    vecs = embed_texts(docs)
    if len(vecs) != len(ids):
        return {"ingested": 0, "error": "Embedding count mismatch."}

    store.upsert(ids, vecs, payloads)

    # refresh cache used by name expansion
    global KNOWN_MEMBERS
    KNOWN_MEMBERS = members

    return {"ingested": len(ids), "members_indexed": sorted(list(KNOWN_MEMBERS))[:50]}

# =========================
# FastAPI app + endpoints
# =========================
app = FastAPI(title="Member Q&A — RAG Service")

@app.get("/health")
def health():
    return {"ok": True, "messages_url": MESSAGES_URL, "members_cached": sorted(list(KNOWN_MEMBERS))[:10]}

@app.post("/ingest", tags=["RAG"])
def ingest_now():
    try:
        res = ingest_messages_once()
        return res
    except Exception as e:
        return JSONResponse({"ingested": 0, "error": str(e)}, status_code=500)

@app.get("/ask", tags=["Q&A"])
def ask(
    q: str = Query(..., description="Natural-language question"),
    top_k: int = Query(TOP_K_DEFAULT, ge=1, le=50),
    debug: int = Query(0, description="Return retrieved contexts if 1"),
):
    try:
        qs = normalize_quotes((q or "").strip())
        if not qs:
            return {"answer": "Please provide a question."}

        q_vec = embed_texts([qs])[0]

        name = extract_member_from_question(qs)
        hits = store.search(q_vec, top_k=top_k, member=name) if name else store.search(q_vec, top_k=top_k)
        contexts = hits.get("contexts", [])

        if not contexts and name:
            hits = store.search(q_vec, top_k=top_k)
            contexts = hits.get("contexts", [])

        if not contexts:
            if name:
                return {
                    "answer": f"I couldn’t find any information about {name} related to your question.",
                    "details": (
                        "It looks like there are no matching records for this member in the database. "
                        "Please check the name spelling or try asking a more general question."
                    ),
                    "status": "no_data",
                }
            else:
                return {
                    "answer": "I couldn’t find any relevant information for your question.",
                    "details": (
                        "This may be because the data has not been ingested yet or the question is too specific. "
                        "Try rephrasing your question or refresh the message index."
                    ),
                    "status": "no_data",
                }

        context_block = "\n\n".join(f"- {c}" for c in contexts)
        user_prompt = (
            "Use ONLY the following context to answer the question. "
            "If the answer is not explicitly present, reply exactly: \"I don't know.\".\n\n"
            f"Question: {qs}\n\n"
            f"Context:\n{context_block}\n\n"
            "Answer (one short sentence):"
        )

        resp = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            temperature=0.2,
            max_tokens=160,
            messages=[
                {"role": "system", "content": "You are precise and only answer from the provided context."},
                {"role": "user", "content": user_prompt},
            ],
        )
        answer = (resp.choices[0].message.content or "").strip()

        if not answer or answer.lower().startswith("i don't know"):
            if name:
                out = {
                    "answer": f"I couldn’t find any information about {name} related to your question.",
                    "details": (
                        "It looks like there are no matching records for this member in the database. "
                        "Please check the name spelling or try asking a more general question."
                    ),
                    "status": "no_data",
                }
            else:
                out = {
                    "answer": "I couldn’t find any relevant information for your question.",
                    "details": (
                        "This may be because the data has not been ingested yet or the question is too specific. "
                        "Try rephrasing your question or refresh the message index."
                    ),
                    "status": "no_data",
                }
            return out

        return {"answer": answer, "contexts": contexts} if debug else {"answer": answer}

    except Exception as e:
        return JSONResponse({"answer": "I don't know.", "error": str(e)}, status_code=500)

# ---- Inngest functions (optional, kept compatible with your code) ----
@inngest_cl.create_function(
    fn_id="RAG: Ingest Messages",
    trigger=inngest.TriggerEvent(event="rag/ingest_messages"),
)
async def rag_ingest_messages(ctx: inngest.Context):
    def _do_ingest(): return ingest_messages_once()
    res = await ctx.step.run("fetch-embed-upsert", _do_ingest, output_type=dict)
    return res

@inngest_cl.create_function(
    fn_id="RAG: Query Messages (AI)",
    trigger=inngest.TriggerEvent(event="rag/query_messages_ai"),
)
async def rag_q_messages_ai(ctx: inngest.Context):
    question = normalize_quotes(ctx.event.data["question"])
    top_k = int(ctx.event.data.get("top_k", TOP_K_DEFAULT))
    q_vec = embed_texts([question])[0]
    name = extract_member_from_question(question)
    hits = store.search(q_vec, top_k=top_k, member=name) if name else store.search(q_vec, top_k=top_k)
    ctxs = hits.get("contexts", [])
    if not ctxs and name:
        hits = store.search(q_vec, top_k=top_k)
        ctxs = hits.get("contexts", [])
    if not ctxs:
        return {"answer": "I don't know.", "sources": hits.get("sources", []), "num_contexts": 0}
    block = "\n\n".join(f"- {c}" for c in ctxs)
    user_prompt = (
        "Use ONLY the following context to answer the question. "
        "If the answer is not explicitly present, reply exactly: \"I don't know.\".\n\n"
        f"Question: {question}\n\n"
        f"Context:\n{block}\n\n"
        "Answer (one short sentence):"
    )
    resp = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        max_tokens=160,
        messages=[
            {"role": "system", "content": "You are precise and only answer from the provided context."},
            {"role": "user", "content": user_prompt},
        ],
    )
    ans = (resp.choices[0].message.content or "").strip()
    if not ans or ans.lower().startswith("i don't know"):
        ans = "I don't know."
    return {"answer": ans, "sources": hits.get("sources", []), "num_contexts": len(ctxs)}

# mount inngest routes
inngest.fast_api.serve(app, inngest_cl, functions=[rag_ingest_messages, rag_q_messages_ai])
