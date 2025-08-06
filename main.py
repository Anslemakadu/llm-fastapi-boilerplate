from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llama_cpp import Llama
from fastapi.responses import RedirectResponse
from huggingface_hub import hf_hub_download
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configuration
REPO_ID = "TheBloke/Mistral-7B-Instruct-v0.1-GGUF"
MODEL_FILE = "mistral-7b-instruct-v0.1.Q4_K_M.gguf"
LOCAL_MODEL_DIR = "/tmp/models"

# Ensure model directory exists and set cache directory
os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)
os.environ["HF_HUB_CACHE"] = "/tmp/hf_cache"

# Download model from HuggingFace Hub
try:
    logger.info(f"Downloading model from HuggingFace Hub: {REPO_ID}/{MODEL_FILE}")
    MODEL_PATH = hf_hub_download(
        repo_id=REPO_ID,
        filename=MODEL_FILE,
        local_dir=LOCAL_MODEL_DIR,
        local_dir_use_symlinks=False
    )
    logger.info(f"Model downloaded successfully to {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to download model: {e}")
    raise

# Get the HF space path
root_path = os.getenv("HF_SPACE_ROOT_PATH", "")

# Force HF Transformers to use a writable cache directory
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["HF_HOME"] = "/tmp/hf_home"

# Initialize FastAPI with configurations
app = FastAPI(
    title="ElevatrAI LLM Server",
    description="LLM inference API for ElevatrAI",
    version="1.0.0",
    root_path=root_path
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the LLM once at startup
try:
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,        # Context window size
        n_threads=4,       # Number of CPU threads to use
        n_gpu_layers=0     # Number of layers to offload to GPU (0 for CPU-only)
    )
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
except Exception as e:
    logger.error(f"Failed to load model from {MODEL_PATH}: {e}")
    raise

class PromptRequest(BaseModel):
    input: str
    max_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9

@app.get("/")
def read_root():
    return RedirectResponse(url="/docs")

@app.post("/generate")
def generate_text(prompt: PromptRequest):
    try:
        # Generate text using the Llama model
        result = llm(
            prompt.input,
            max_tokens=prompt.max_tokens,
            temperature=prompt.temperature,
            top_p=prompt.top_p
        )
        return {"output": result["choices"][0]["text"]}
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return {"output": f"⚠️ Error: {str(e)}"}
