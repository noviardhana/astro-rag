---
title: Research Navigator for Astronomy
emoji: 🔭
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: {sdk_version}
python_version: "3.11"
app_file: app.py
pinned: false
---

# Research Navigator for Astronomy

RAG assistant for astronomy literature: NASA ADS abstracts, hybrid search (semantic + BM25) with a reranker,
answers by Gemini with `[n]` citations. Ask in Indonesian or English.

Needs the Space secrets `GEMINI_API_KEY` and `NASA_ADS_API` (and optionally `APP_PASSWORD`, `MODEL_GEMINI`).
