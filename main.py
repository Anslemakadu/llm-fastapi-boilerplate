from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import pipeline
from fastapi.responses import RedirectResponse
import requests

import os

root_path = os.getenv("HF_SPACE_ROOT_PATH", "")

# Force HF Transformers to use a writable cache directory
os.environ["TRANSFORMERS_CACHE"] = "/tmp/hf_cache"
os.environ["HF_HOME"] = "/tmp/hf_home"

app = FastAPI(root_path=root_path)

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
        response = requests.post(LLM_SERVER_URL, json={"input": prompt}, timeout=10)
        result = response.json()
        return {"output": result[0]['generated_text']}
    except Exception as e:
        return {"output": f"⚠️ Error: {str(e)}"}
