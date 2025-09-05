import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import GenerateRequest, ChatRequest
from app.llm_utils import generate_response, chat_response, model_info

app = FastAPI(title="LLM FastAPI Boilerplate", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/health")
def health():
    return {"status": "ok", "model": model_info()}

@app.post("/generate")
def generate(req: GenerateRequest):
    t0 = time.time()
    text = generate_response(
        req.prompt,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        max_tokens=req.max_tokens
    )
    return {"response": text, "latency_ms": round((time.time()-t0)*1000)}

@app.post("/chat")
def chat(req: ChatRequest):
    t0 = time.time()
    text = chat_response(req.session_id, req.message, temperature=req.temperature, max_tokens=req.max_tokens)
    return {"response": text, "latency_ms": round((time.time()-t0)*1000)}
