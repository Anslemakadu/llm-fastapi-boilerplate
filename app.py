from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import pipeline

app = FastAPI()

# Load the LLM once at startup
generator = pipeline("text-generation", model="gpt2")

class PromptRequest(BaseModel):
    input: str

@app.post("/generate")
def generate_text(prompt: PromptRequest):
    try:
        result = generator(prompt.input, max_length=100, do_sample=True)
        return {"output": result[0]['generated_text']}
    except Exception as e:
        return {"output": f"⚠️ Error: {str(e)}"}
