import os
import logging

# Set cache directories before importing any ML libraries
os.environ["TRANSFORMERS_CACHE"] = "/code/.cache/huggingface"
os.environ["HF_HOME"] = "/code/.cache/huggingface"
os.environ["HF_HUB_CACHE"] = "/code/.cache/huggingface/hub"
os.environ["TORCH_HOME"] = "/code/.cache/torch"
os.environ["XDG_CACHE_HOME"] = "/code/.cache"

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from fastapi.responses import RedirectResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Model configuration
MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Load model and tokenizer
try:
    logger.info(f"Loading model and tokenizer from {MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    chat = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=0 if torch.cuda.is_available() else -1,
        model_kwargs={"torch_dtype": torch.float32}
    )
    # Warm-up the model
    chat("Hello, how are you?", max_new_tokens=5)
    logger.info("Model and tokenizer loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    raise

# Initialize chat history
chat_history = []

# Get the HF space path
root_path = os.getenv("HF_SPACE_ROOT_PATH", "")

# Force HF Transformers to use a writable cache directory
os.makedirs("/tmp/hf_cache", exist_ok=True)
os.chmod("/tmp/hf_cache", 0o777)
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

class PromptRequest(BaseModel):
    input: str
    max_tokens: int = 150
    temperature: float = 0.7
    clear_history: bool = False

def get_chat_response(user_input: str, max_tokens: int = 150, temperature: float = 0.7):
    global chat_history
    chat_history.append({"role": "User", "content": user_input})
    
    # Build prompt from chat history
    prompt = ""
    for turn in chat_history:
        prompt += f"{turn['role']}: {turn['content']}\n"
    prompt += "Assistant:"

    try:
        response = chat(
            prompt,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            num_return_sequences=1
        )[0]["generated_text"]
        
        # Extract only assistant's reply
        assistant_reply = response.split("Assistant:")[-1].strip()
        chat_history.append({"role": "Assistant", "content": assistant_reply})
        
        return assistant_reply
    except Exception as e:
        logger.error(f"Generation error: {e}")
        return f"⚠️ Error: {str(e)}"

@app.get("/")
def read_root():
    return RedirectResponse(url="/docs")

@app.post("/generate")
def generate_text(prompt: PromptRequest):
    global chat_history
    
    if prompt.clear_history:
        chat_history = []
        return {"output": "Chat history cleared"}
    
    response = get_chat_response(
        prompt.input,
        max_tokens=prompt.max_tokens,
        temperature=prompt.temperature
    )
    return {"output": response, "history": chat_history}
