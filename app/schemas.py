"""
schemas.py – Pydantic models for FastAPI LLM endpoints.

This file defines both request and response schemas for:
1. Single-shot text generation
2. Conversational (chat-style) interactions

Having explicit schemas ensures:
- Input validation
- Consistent API responses
- Clear documentation in the FastAPI Swagger UI (/docs)

Author: Anslem Akadu (Open Source Release)
"""

from pydantic import BaseModel, Field
from typing import Optional


# ------------------------------
# Request Schemas
# ------------------------------

class GenerateRequest(BaseModel):
    """
    Schema for single-shot text generation requests.
    """

    prompt: str = Field(
        ...,
        description="The input text prompt to generate a response for.",
        example="Explain the difference between supervised and unsupervised learning.",
    )
    temperature: Optional[float] = Field(
        0.7,
        description="Controls randomness in generation. Higher = more creative.",
        example=0.8,
    )
    top_p: Optional[float] = Field(
        0.9,
        description="Nucleus sampling. Only tokens with cumulative probability <= top_p are considered.",
        example=0.95,
    )
    top_k: Optional[int] = Field(
        40,
        description="Restricts sampling to the top_k most likely tokens.",
        example=50,
    )
    max_tokens: Optional[int] = Field(
        200,
        description="Maximum number of tokens to generate in the response.",
        example=150,
    )


class ChatRequest(BaseModel):
    """
    Schema for conversational (chat-style) requests.
    """

    session_id: str = Field(
        ...,
        description="Unique identifier for the chat session (used to maintain context).",
        example="session_12345",
    )
    message: str = Field(
        ...,
        description="User message or query to send to the chatbot.",
        example="Can you help me write a Python function for quicksort?",
    )
    temperature: Optional[float] = Field(
        0.7,
        description="Controls randomness in generation. Higher = more creative.",
        example=0.6,
    )
    max_tokens: Optional[int] = Field(
        200,
        description="Maximum number of tokens to generate in the chatbot’s reply.",
        example=120,
    )


# ------------------------------
# Response Schemas
# ------------------------------

class GenerateResponse(BaseModel):
    """
    Schema for responses from the /generate endpoint.
    """

    response: str = Field(
        ...,
        description="The generated text from the model.",
        example="Supervised learning uses labeled data, while unsupervised learning finds patterns in unlabeled data.",
    )
    latency_ms: int = Field(
        ...,
        description="Time taken (in milliseconds) to process the request and generate a response.",
        example=85,
    )


class ChatResponse(BaseModel):
    """
    Schema for responses from the /chat endpoint.
    """

    response: str = Field(
        ...,
        description="The chatbot’s reply based on conversation history.",
        example="Sure! Here's a Python implementation of quicksort...",
    )
    latency_ms: int = Field(
        ...,
        description="Time taken (in milliseconds) to process the chat request.",
        example=120,
    )
