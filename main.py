# ElevatrAI LLM Server - Career Coaching Specialized
import os
import re
import time
import glob
import logging
import json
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
from fastapi.responses import RedirectResponse, JSONResponse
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
# Runtime download from HF hub configuration
MODEL_REPO = os.environ.get("MODEL_REPO", "TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")  # Default model
MODEL_FILENAME = os.environ.get("MODEL_FILENAME", "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")  # Default filename

# Thread & context tuning
N_THREADS = int(os.environ.get("N_THREADS", "4"))
N_CTX = int(os.environ.get("N_CTX", "1024"))

# Setup model directory in HF Spaces
MODEL_DIR = "/tmp/models"
os.makedirs(MODEL_DIR, exist_ok=True)

# HF token configuration
HF_TOKEN = os.environ.get("HF_HUB_TOKEN", None)
if HF_TOKEN:
    logger.info("HF_HUB_TOKEN provided — logging in to HF hub")
    hf_login(token=HF_TOKEN)
    
    
    
# ---------------- Utility Functions ----------------
def safe_json_extract(text: str):
    """
    Attempts to extract the first valid JSON object/array from the given text.
    Falls back to raising ValueError if no JSON found.
    """
    try:
        # Try direct parse first
        return json.loads(text)
    except json.JSONDecodeError:
        # Attempt to extract JSON substring with regex
        match = re.search(r'(\{.*\}|\[.*\])', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                raise ValueError("Extracted JSON is still invalid.")
        raise ValueError("No valid JSON found in model output.")

# ---------------- Model Download Logic ----------------
def download_model() -> str:
    """Download model from HuggingFace Hub"""
    logger.info(f"Downloading {MODEL_FILENAME} from {MODEL_REPO}")
    try:
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME,
            local_dir=MODEL_DIR,
            local_dir_use_symlinks=False,
            token=HF_TOKEN
        )
        logger.info(f"Successfully downloaded model to {model_path}")
        return model_path
    except Exception as e:
        logger.error(f"Failed to download model: {str(e)}")
        raise RuntimeError(f"Model download failed: {str(e)}")

# ---------------- Load Model ----------------
try:
    t0 = time.time()
    # Always try to download/update model
    MODEL_PATH = download_model()
    
    logger.info(f"Loading Llama model at {MODEL_PATH}")
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=N_CTX,
        n_threads=N_THREADS,
        n_gpu_layers=0
    )
    
    # Warm-up inference
    _ = llm("Hello!", max_tokens=8)
    logger.info(f"Model loaded and warmed up in {time.time()-t0:.2f}s")
    
except Exception as e:
    logger.exception("Failed to initialize model")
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

# Gap Analysis / Beginner Detection
def build_prompt_step1(context: BackendContext, user_message: str) -> str:
    from_scratch = not context.known_skills or all(s.strip() == "" for s in context.known_skills)

    if from_scratch:
        skill_part = (
            "The user has NO prior skills or experience. "
            "Create a foundation learning plan starting from zero."
        )
    else:
        skill_part = (
            f"Known Skills: {', '.join(context.known_skills)}\n"
            f"Skills to Learn: {', '.join(context.learn_skills)}"
        )

    return f"""
You are an expert career analyst.
Target Role: {context.target_role}
{skill_part}
Full Skillset: {', '.join(context.full_skillset)}

User message: {user_message}

Output ONLY in JSON:
{{
    "missing_skills": [...],
    "unnecessary_skills": [...],
    "recommendations": [...]
}}
"""

# Roadmap
def build_prompt_step2(step1_output: dict, from_scratch: bool) -> str:
    base = f"You are a professional career coach. Based on this skill gap analysis: {step1_output}\n"
    
    if from_scratch:
        base += (
            "The user is a complete beginner. Start with foundational skills "
            "before moving to intermediate and advanced ones. "
            "Include small, confidence-building projects early."
        )
    else:
        base += "Create a targeted roadmap that fills the identified skill gaps."

    return base + """
Create a 3–5 stage learning roadmap. Each stage must have:
- Goal
- Weeks
- Project/Exercise
- 3 high-quality FREE resources
Output as JSON array.
"""


def build_prompt_step3(step2_output: dict) -> str:
    return f"""
You are an engaging AI assistant.
Convert this roadmap into a clear, inspiring summary for the user:
{step2_output}

Make it under 300 words.
End with 2 follow-up questions.
"""


@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.post("/chat")
def chat(req: ChatRequest):
    try:
        from_scratch = not req.context.known_skills or all(s.strip() == "" for s in req.context.known_skills)

        # Step 1
        p1 = build_prompt_step1(req.context, req.user_message)
        r1 = llm(p1)
        raw1 = r1["choices"][0].get("text", "").strip()
        if not raw1:
            raise ValueError("LLM returned empty output for Step 1")
        data1 = safe_json_extract(raw1)

        # Step 2
        p2 = build_prompt_step2(data1, from_scratch)
        r2 = llm(p2)
        data2 = json.loads(r2["choices"][0]["text"])

        # Step 3
        p3 = build_prompt_step3(data2)
        r3 = llm(p3)
        final_message = r3["choices"][0]["text"].strip()

        # Return consistent format
        return {
            "output": {
                "analysis": data1,
                "roadmap": data2,
                "final_message": final_message
            }
        }
        
    except Exception as e:
        logger.exception("Chat endpoint error")
        return JSONResponse(status_code=500, content={"error": str(e)})
