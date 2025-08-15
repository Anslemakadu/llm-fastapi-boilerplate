# ElevatrAI LLM Server - Career Coaching Specialized
import os

# --- setting caches BEFORE importing huggingface_hub/llama libs ---
os.environ.setdefault("HOME", "/tmp")
os.environ.setdefault("HF_HOME", "/tmp/hf_home")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/tmp/hf_cache")
os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/hf_cache")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg_cache")

# Ensure dirs exist
for key in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE", "XDG_CACHE_HOME"):
    os.makedirs(os.environ[key], exist_ok=True)

import re
import time
import glob
import logging
import json
from typing import List, Dict, Optional

# FastAPI imports
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel
from huggingface_hub import hf_hub_download, login as hf_login
from llama_cpp import Llama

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

# ---------------- CONFIG ----------------
# Runtime download from HF hub configuration
MODEL_REPO = os.environ.get("MODEL_REPO", "TheBloke/Mistral-7B-Instruct-v0.2-GGUF")  # Default model
MODEL_FILENAME = os.environ.get("MODEL_FILENAME", "mistral-7b-instruct-v0.2.Q3_K_S.gguf")  # Default filename
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "256"))

# Thread & context tuning
N_THREADS = int(os.environ.get("N_THREADS",  str(os.cpu_count())))
N_CTX = int(os.environ.get("N_CTX", "512"))

# Setup model directory in HF Spaces
# MODEL_DIR = "/tmp/models"
# os.makedirs(MODEL_DIR, exist_ok=True)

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
        # Ensure cache directory exists
        cache_dir = os.getenv("MODEL_CACHE", "/code/models")
        os.makedirs(cache_dir, exist_ok=True)
        
        # hub cache used internally by huggingface_hub
        hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE", "/tmp/hf_cache")
        os.makedirs(hub_cache, exist_ok=True)
        
        model_path = hf_hub_download(
            repo_id=MODEL_REPO,
            filename=MODEL_FILENAME,
            cache_dir=hub_cache,
            # local_dir=cache_dir,
            # local_dir_use_symlinks=False,
            token=HF_TOKEN
        )
        
        logger.info(
            f"Successfully downloaded model to {model_path}"
            f"(hub_cache={hub_cache}, local_dir={cache_dir}"
            )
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
        n_gpu_layers=0,
        n_batch=BATCH_SIZE
    )
    
    # Warm-up inference
    _ = llm("Hello!", max_tokens=4, temperature=0.0)
    logger.info(f"Model loaded and warmed up in {time.time()-t0:.2f}s")
    
except Exception as e:
    logger.exception("Failed to initialize model")
    raise

# ---------------- Inline generate_response ----------------
def generate_response(prompt: str) -> str:
    """
    Generate a response from the already-loaded LLaMA model.
    Keeps formatting simple, trims spaces, and avoids model echo.
    """
    try:
        formatted_prompt = f"""[INST] {prompt} [/INST]"""
        output = llm(
            formatted_prompt,
            max_tokens=256,
            stop=["</s>"],
            echo=False
        )
        return output["choices"][0]["text"].strip()
    except Exception as e:
        logger.error(f"Error generating response: {str(e)}")
        return f"[Error generating response: {str(e)}]"

# ---------------- FastAPI ----------------
app = FastAPI(title="ElevatrAI LLM (GGUF)", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------- Request Models ----------
class SkillGapRequest(BaseModel):
    role: str
    known_skills: List[str]
    missing_skills: List[str]

class RoadmapRequest(BaseModel):
    skills: List[str]
    learner_hours_per_week: Optional[int] = 10
    experience_level: Optional[str] = "beginner"

class ChatRequest(BaseModel):
    session_id: str
    message: str

# Conversation Memory
conversation_history: Dict[str, List[Dict[str, str]]] = {}

# ---------------- Routes ----------------
# documentation redirect
@app.get("/")
def root():
    return RedirectResponse(url="/docs")

# Skill Gap Endpoint
@app.post("/skillgap")
async def skill_gap(req: SkillGapRequest):
    prompt = (
    f"You are a career coach.\n"
    f"The user is targeting the role of {req.role}.\n"
    f"They have these skills: {', '.join(req.known_skills)}.\n"
    f"They are missing these skills: {', '.join(req.missing_skills)}.\n"
    
    "Present your response in the following structure:\n"
    "• Target Role: <role>\n"
    "• Known Skills:\n"
    "   - <skill 1>\n"
    "   - <skill 2>\n"
    "• Missing Skills:\n"
    "   - <skill 1>\n"
    "   - <skill 2>\n"
    "• Why the Missing Skills Matter:\n"
    "   - Explain clearly and encouragingly why each missing skill is important for succeeding in the target role, "
    "how it complements their known skills, and how it impacts their career growth.\n\n"
    
    "Use a friendly, encouraging tone while keeping the bullet point structure exactly as shown above. "
    "Do not list resources."
    )
    response = generate_response(prompt)
    return {"message": response}


# Roadmap Endpoint
@app.post("/roadmap")
async def roadmap(req: RoadmapRequest):
    prompt = f"""
    You are an expert career mentor. The user wants to learn these skills: {", ".join(req.skills)}.
    Assume they are at {req.experience_level} level and can study {req.learner_hours_per_week} hours per week.
    
    Create a learning roadmap that:
    1. Decides the best learning order.
    2. Estimates realistic time to learn each skill (in weeks or months).
    3. Groups skills into phases with milestones.
    4. Includes motivational tips.

    Output in two parts:
    (1) JSON with keys: "phases" -> list of {"phase": name, "skills": [list], "duration": "X weeks"}  
    (2) Human-friendly explanation.
    """
    response = generate_response(prompt)
    return {"roadmap": response}

# Chat Endpoint (with memory)
@app.post("/chat")
async def chat(req: ChatRequest):
    # Initialize session if new
    if req.session_id not in conversation_history:
        conversation_history[req.session_id] = [{
            "role": "system",
            "content": "You are ElevatrAI, a career coach. Stay in character and always provide helpful, clear, and encouraging career guidance."
        }]

    # Append user message
    conversation_history[req.session_id].append({"role": "user", "content": req.message})

    # Build conversation context for LLM
    conversation_prompt = ""
    for turn in conversation_history[req.session_id]:
        if turn["role"] == "user":
            conversation_prompt += f"User: {turn['content']}\n"
        else:
            conversation_prompt += f"Assistant: {turn['content']}\n"

    conversation_prompt += "Assistant:"

    # Get model response
    response = generate_response(conversation_prompt)

    # Append assistant reply to history
    conversation_history[req.session_id].append({"role": "assistant", "content": response})

    return {"message": response, "history": conversation_history[req.session_id]}