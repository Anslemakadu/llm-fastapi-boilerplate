"""
main.py – FastAPI entrypoint for serving a local GGUF LLM.

Exposes three endpoints:
1. /health   -> Model and service info
2. /generate -> Single-shot text generation
3. /chat     -> Conversational chat with session history

Author: Anslem Akadu (Open Source Release)
"""

import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.schemas import (
    GenerateRequest,
    ChatRequest,
    GenerateResponse,
    ChatResponse,
)
from app.llm_utils import generate_response, chat_response, model_info


# ------------------------------
# App Initialization
# ------------------------------

app = FastAPI(
    title="LLM FastAPI Boilerplate",
    version="1.0",
    description="A production-ready FastAPI template for serving local GGUF models.",
)

# Allow cross-origin requests (useful for web apps)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, restrict this to trusted domains
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------
# Routes
# ------------------------------

@app.get("/", include_in_schema=False)
async def root():
    # Redirect root (/) to the built-in Swagger docs
    return RedirectResponse(url="/docs")

@app.get("/health")
def health():
    """
    Health check endpoint.

    Returns:
        dict: Basic service status and model configuration info.
    """
    return {"status": "ok", "model": model_info()}


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    """
    Single-shot text generation endpoint.

    Args:
        req (GenerateRequest): Input prompt and decoding parameters.

    Returns:
        GenerateResponse: Generated text and latency.
    """
    t0 = time.time()
    text = generate_response(
        req.prompt,
        temperature=req.temperature,
        top_p=req.top_p,
        top_k=req.top_k,
        max_tokens=req.max_tokens,
    )
    return GenerateResponse(
        response=text,
        latency_ms=round((time.time() - t0) * 1000),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Conversational chat endpoint with session-based memory.

    Args:
        req (ChatRequest): Session ID, user message, and decoding parameters.

    Returns:
        ChatResponse: Chatbot reply and latency.
    """
    t0 = time.time()
    text = chat_response(
        req.session_id,
        req.message,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
    )
    return ChatResponse(
        response=text,
        latency_ms=round((time.time() - t0) * 1000),
    )
