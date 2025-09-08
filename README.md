---
title: LLM FastAPI Boilerplate
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: docker
app_file: app/main.py
pinned: true
short_description: Production-ready FastAPI service for GGUF language models
---

# ⚡ LLM FastAPI Boilerplate

A robust backend service for deploying GGUF language models using FastAPI and Docker.

## 🎯 Overview

This boilerplate provides a production-ready API for serving Large Language Models, with focus on type safety, easy deployment, and standardized interfaces.

## ✨ Key Features

- **Type-Safe Backend**: FastAPI with comprehensive request/response typing
- **Model Support**: GGUF format via `llama-cpp-python`
- **Production Ready**: CORS support, health checks, and Docker deployment
- **Flexible**: Configurable inference parameters (temperature, top_p, top_k)
- **Developer Friendly**: OpenAPI documentation included

## 📂 Project Structure

```
.
├── app/
│   ├── main.py        # FastAPI application and routes
│   ├── schemas.py     # Pydantic data models
│   ├── llm_utils.py   # LLM inference engine
│   └── __init__.py
├── requirements.txt   # Dependencies
├── Dockerfile        # Container configuration
└── README.md
```

## 🚀 Getting Started

### Local Development

```bash
git clone https://github.com/Anslemakadu/llm-fastapi-boilerplate
cd llm-fastapi-boilerplate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 7860
```

API documentation available at: http://localhost:7860/docs
### Docker Deployment

```bash
docker build -t llm-fastapi-boilerplate .
docker run -p 7860:7860 llm-fastapi-boilerplate
```

## 🔗 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System status and model information |
| `/generate` | POST | Single-turn text generation |
| `/chat` | POST | Multi-turn conversation |

## ⚙️ Configuration

| Environment Variable | Description | Default |
|---------------------|-------------|---------|
| `MODEL_REPO` | Hugging Face model repository | TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF |
| `MODEL_FILENAME` | GGUF model file | tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf |
| `BATCH_SIZE` | Inference batch size | 16 |
| `N_THREADS` | CPU thread count | System CPU count |
| `N_CTX` | Context window size | 1024 |
| `HF_HUB_TOKEN` | HuggingFace API token (optional) | None |

## 📝 Example Usage

```bash
curl -X POST "https://anslem19-llm-fastapi-boilerplate.hf.space/chat" \
-H "Content-Type: application/json" \
-d '{
  "session_id": "demo",
  "message": "Hello LLM Boilerplate!"
}'
```

## 📄 License

MIT License © 2025 Anslem Akadu

