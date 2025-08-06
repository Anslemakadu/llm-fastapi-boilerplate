---
title: ElevatrAI LLM Server
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: docker
app_file: main.py
pinned: false
short_description: ElevatrAI LLM for smart career planning and guidance
---

# ElevatrAI - Phi-2 Career Coach API

This is a lightweight LLM backend for ElevatrAI powered by Microsoft’s Phi-2 (Q4_K_M). Deployed using `llama-cpp-python` on CPU-only HF Space.

## API Endpoint

**POST /chat**

```json
{
  "prompt": "Your prompt here"
}


