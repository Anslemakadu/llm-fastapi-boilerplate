# ElevatrAI LLM Server - Career Coaching Specialized
import os
import time
import glob
import logging
from typing import List, Dict, Optional

# Configure cache directories before imports
os.makedirs("/tmp/hf_cache", exist_ok=True)
os.makedirs("/tmp/models", exist_ok=True)
os.environ.update({
    "TRANSFORMERS_CACHE": "/tmp/hf_cache",
    "HF_HOME": "/tmp/hf_home",
    "HF_HUB_CACHE": "/tmp/hf_cache/hub",
    "TORCH_HOME": "/tmp/torch_cache",
    "XDG_CACHE_HOME": "/tmp/xdg_cache"
})

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from huggingface_hub import hf_hub_download, login as hf_login

# Import llama_cpp with proper error handling
try:
    from llama_cpp import Llama
except ImportError:
    raise ImportError(
        "llama-cpp-python is not installed. Please install it with:\n"
        "pip install llama-cpp-python==0.2.57"
    )

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("elevatrai-llm")
import os
import time
import glob
import logging
from typing import List, Dict, Optional

# --- setting caches BEFORE importing huggingface_hub/llama libs ---
# writable tmp locations in HF Spaces
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["HF_HOME"] = "/tmp/hf_home"
os.environ["HF_HUB_CACHE"] = "/tmp/hf_cache/hub"
os.environ["TORCH_HOME"] = "/tmp/torch_cache"
os.environ["XDG_CACHE_HOME"] = "/tmp/xdg_cache"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from huggingface_hub import hf_hub_download, login as hf_login
from llama_cpp import Llama

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("elevatrai-llm")

# ---------------- CONFIG ----------------
# Runtime download from HF hub, set these env vars in your Space:
# MODEL_REPO (namespace/repo) and MODEL_FILENAME (exact gguf filename)
MODEL_REPO = os.environ.get("TheBloke/phi-1_5-GGUF", "").strip()  
MODEL_FILENAME = os.environ.get("phi-1_5.Q4_K_M.gguf", "").strip()  

# Thread & context tuning
N_THREADS = int(os.environ.get("N_THREADS", "4"))
N_CTX = int(os.environ.get("N_CTX", "1024"))

# Local paths
REPO_MODELS_DIR = "./models"      # where you may have committed .gguf locally (not recommended to commit)
TMP_MODELS_DIR = "/tmp/models"    # writable
os.makedirs(TMP_MODELS_DIR, exist_ok=True)

# HF token if private models needed
HF_TOKEN = os.environ.get("HF_HUB_TOKEN", None)
if HF_TOKEN:
    logger.info("HF_HUB_TOKEN provided — logging in to HF hub")
    hf_login(token=HF_TOKEN)

# ---------------- Model locating logic ----------------
def find_local_gguf() -> Optional[str]:
    # look for any .gguf in repo ./models
    patterns = [os.path.join(REPO_MODELS_DIR, "*.gguf"), os.path.join(REPO_MODELS_DIR, "**", "*.gguf")]
    for p in patterns:
        files = glob.glob(p, recursive=True)
        if files:
            # pick first found
            logger.info(f"Found local gguf model: {files[0]}")
            return files[0]
    return None

def download_model_from_hub(repo_id: str, filename: str, local_dir: str) -> str:
    logger.info(f"Downloading {filename} from {repo_id} into {local_dir}")
    path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir,
                           local_dir_use_symlinks=False, token=HF_TOKEN)
    logger.info(f"Downloaded model to {path}")
    return path

MODEL_PATH = None

# Prefer local ./models/*.gguf if present
local = find_local_gguf()
if local:
    MODEL_PATH = local
else:
    # Otherwise try to download from HF hub if MODEL_REPO and MODEL_FILENAME set
    if MODEL_REPO and MODEL_FILENAME:
        try:
            MODEL_PATH = download_model_from_hub(MODEL_REPO, MODEL_FILENAME, TMP_MODELS_DIR)
        except Exception as e:
            logger.exception("Model download failed")
            raise
    else:
        raise RuntimeError("No GGUF model found locally and MODEL_REPO/MODEL_FILENAME not set. "
                           "Place a .gguf in ./models or set MODEL_REPO & MODEL_FILENAME env vars.")

# ---------------- load llama-cpp model ----------------
try:
    t0 = time.time()
    logger.info(f"Loading Llama model at {MODEL_PATH} with n_ctx={N_CTX}, n_threads={N_THREADS}")
    llm = Llama(model_path=MODEL_PATH, n_ctx=N_CTX, n_threads=N_THREADS, n_gpu_layers=0)
    # warm-up (small)
    _ = llm("Hello.", max_tokens=8)
    logger.info(f"Model loaded and warmed in {time.time()-t0:.2f}s")
except Exception as e:
    logger.exception("Failed to load Llama model")
    raise

# ---------------- FastAPI ----------------
app = FastAPI(title="ElevatrAI LLM (GGUF)", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------- request/response schemas ----------
class BackendContext(BaseModel):
    target_role: str
    known_skills: List[str]
    learn_skills: List[str]
    full_skillset: List[str]
    resources: Dict[str, object]
    backend_summary: Optional[str] = None

class ChatRequest(BaseModel):
    user_message: str
    context: BackendContext
    max_tokens: int = 200
    temperature: float = 0.7
    clear_history: bool = False

# process-scoped chat memory; in prod store per user session
chat_memory: List[Dict[str,str]] = []

def build_prompt(context: BackendContext, history: List[Dict[str,str]], user_message: str) -> str:
    immutable = (
        "You are a helpful, friendly career coach on ElevatrAI.\n"
        f"Goal: Help the user become a {context.target_role}.\n"
        f"Known: {', '.join(context.known_skills)}\n"
        f"To Learn: {', '.join(context.learn_skills)}\n"
        f"Full Skillset: {context.full_skillset}\n\nResources:\n"
    )
    for k, v in (context.resources or {}).items():
        immutable += f"- {k}: {v}\n"
    if context.backend_summary:
        immutable += f"\nBackend Summary: {context.backend_summary}\n"
    immutable += (
        "\nInstructions:\n"
        "1) Produce a concise 3-5 stage learning roadmap. For each stage give outcomes, weeks, "
        "and a concrete exercise/project.\n"
        "2) If resource is 'No resource found', suggest one high-quality free resource (title + short URL).\n"
        "3) Add 2 follow-up questions to keep the user engaged.\n"
        "Be concise and include URLs when available.\n\n"
    )

    # build short role-formatted history (last 3 user/assistant turns)
    hist_str = ""
    last_turns = history[-6:]
    for t in last_turns:
        hist_str += f"{t.get('role','User')}: {t.get('content','')}\n"

    hist_str += f"User: {user_message}\nAssistant:"
    return immutable + "\n" + hist_str

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.post("/chat")
def chat(req: ChatRequest):
    global chat_memory
    if req.clear_history:
        chat_memory = []
        return {"output": "Chat history cleared."}

    chat_memory.append({"role": "User", "content": req.user_message})
    prompt = build_prompt(req.context, chat_memory, req.user_message)
    logger.info(f"Prompt chars: {len(prompt)}")

    try:
        t0 = time.time()
        resp = llm(prompt, max_tokens=req.max_tokens, temperature=req.temperature)
        generated = resp["choices"][0]["text"].strip()
        elapsed = time.time() - t0
        chat_memory.append({"role": "Assistant", "content": generated})
        # keep memory small
        if len(chat_memory) > 20:
            chat_memory = chat_memory[-20:]
        logger.info(f"Inference took {elapsed:.2f}s")
        return {"output": generated, "time_s": elapsed, "history": chat_memory}
    except Exception as e:
        logger.exception("Generation error")
        return {"output": f"⚠️ Error during generation: {str(e)}"}
