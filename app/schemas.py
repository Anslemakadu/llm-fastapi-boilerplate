from pydantic import BaseModel
from typing import List, Optional

class GenerateRequest(BaseModel):
    prompt: str
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    top_k: Optional[int] = 40
    max_tokens: Optional[int] = 200

class ChatRequest(BaseModel):
    session_id: str
    message: str
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 200