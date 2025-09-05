"""
# LLM Utilities for GGUF Models (llama.cpp backend)

This module provides:
- Model download from Hugging Face Hub
- Local caching setup (host + Spaces compatible)
- Model initialization (llama-cpp-python)
- Response generation (single prompt or multi-turn chat)
- Session-based conversation history

Author: Anslem Akadu (Open Source Release)
"""

import os
import time
import logging
from typing import Dict, List, Optional
from huggingface_hub import hf_hub_download, login as hf_login

# -------------------------
# Import llama.cpp backend
# -------------------------
try:
    from llama_cpp import Llama
except ImportError as e:
    raise ImportError(
        "llama-cpp-python is required.\n"
        "Install with: pip install llama-cpp-python==0.2.57"
    ) from e

# -------------------------
# Cache Directories
# -------------------------
DEFAULT_CACHE = os.path.expanduser("~/.cache/huggingface")

os.environ.setdefault("HF_HOME", os.path.join(DEFAULT_CACHE, "hf_home"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(DEFAULT_CACHE, "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(DEFAULT_CACHE, "transformers"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(DEFAULT_CACHE, "xdg"))

for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME"):
    os.makedirs(os.environ[key], exist_ok=True)

# -------------------------
# Logging Setup
# -------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("llm-utils")

# -------------------------
# Configuration (from env)
# -------------------------
MODEL_REPO: str   = os.environ.get("MODEL_REPO", "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
MODEL_FILENAME: str = os.environ.get("MODEL_FILENAME", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

BATCH_SIZE: int = int(os.environ.get("BATCH_SIZE", "16"))
N_THREADS: int  = int(os.environ.get("N_THREADS", str(os.cpu_count())))
N_CTX: int      = int(os.environ.get("N_CTX", "1024"))

HF_TOKEN: Optional[str] = os.environ.get("HF_HUB_TOKEN", None)

if HF_TOKEN:
    logger.info("HF_HUB_TOKEN provided — logging into Hugging Face Hub")
    hf_login(token=HF_TOKEN)

# -------------------------
# Conversation Memory
# -------------------------
conversation_history: Dict[str, List[Dict[str, str]]] = {}

# -------------------------
# Model Download & Init
# -------------------------
def download_model() -> str:
    """
    Download the configured model file from Hugging Face Hub.
    Returns the local path to the GGUF model.
    """
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", os.path.join(DEFAULT_CACHE, "hub"))
    os.makedirs(hub_cache, exist_ok=True)

    path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
        cache_dir=hub_cache,
        token=HF_TOKEN
    )
    logger.info(f"Model downloaded at: {path}")
    return path

logger.info("Loading model...")
t0 = time.time()
MODEL_PATH = download_model()
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=N_CTX,
    n_threads=N_THREADS,
    n_gpu_layers=0,   # Adjust if you have GPU
    n_batch=BATCH_SIZE
)
# Warm-up run
_ = llm("Hello!", max_tokens=4, temperature=0.0)
logger.info(f"Model loaded & warmed in {time.time()-t0:.2f}s")

# -------------------------
# Response Generation
# -------------------------
def generate_response(
    prompt: str,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 40,
    max_tokens: int = 200
) -> str:
    """
    Generate a response from the model given a single prompt.

    Args:
        prompt (str): The user input text
        temperature (float): Controls randomness (higher = more random)
        top_p (float): Nucleus sampling threshold
        top_k (int): Limits to top-K probable tokens
        max_tokens (int): Maximum output tokens

    Returns:
        str: Model's text response
    """
    formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    out = llm(
        formatted,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stop=["<|end|>", "<|endoftext|>"]
    )
    return out["choices"][0]["text"].strip()

def chat_response(session_id: str, message: str, temperature: float = 0.7, max_tokens: int = 200) -> str:
    """
    Generate a response while maintaining per-session conversation history.

    Args:
        session_id (str): Unique session identifier
        message (str): User's input message
        temperature (float): Sampling temperature
        max_tokens (int): Max output tokens

    Returns:
        str: Assistant's reply
    """
    # Initialize session if new
    if session_id not in conversation_history:
        conversation_history[session_id] = [
            {"role": "system", "content": "You are a helpful assistant."}
        ]
    conversation_history[session_id].append({"role": "user", "content": message})

    # Build conversation transcript
    convo = []
    for turn in conversation_history[session_id]:
        role = "User" if turn["role"] == "user" else "Assistant"
        if turn["role"] == "system":
            role = "Assistant"
        convo.append(f"{role}: {turn['content']}")
    convo.append("Assistant:")

    # Generate response
    response = generate_response("\n".join(convo), temperature=temperature, max_tokens=max_tokens)
    conversation_history[session_id].append({"role": "assistant", "content": response})
    return response

def model_info() -> Dict[str, str]:
    """Return model configuration details."""
    return {
        "model_repo": MODEL_REPO,
        "model_filename": MODEL_FILENAME,
        "n_ctx": N_CTX,
        "n_threads": N_THREADS,
        "batch_size": BATCH_SIZE
    }
