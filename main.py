from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import pipeline
from fastapi.responses import RedirectResponse

import os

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
generator = pipeline("text-generation", model="gpt2")

class PromptRequest(BaseModel):
    input: str

@app.get("/")
def read_root():
    return RedirectResponse(url="/docs")

@app.post("/generate")
def generate_text(prompt: PromptRequest):
    try:
        result = generator(prompt.input, max_length=100, do_sample=True)
        return {"output": result[0]['generated_text']}
    except Exception as e:
        return {"output": f"⚠️ Error: {str(e)}"}
