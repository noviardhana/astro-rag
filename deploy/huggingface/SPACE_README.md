---
title: Research Navigator for Astronomy
emoji: 🔭
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# Research Navigator for Astronomy

RAG assistant for astronomy literature: NASA ADS abstracts, hybrid search (semantic + BM25) with a reranker,
answers by Gemini with `[n]` citations. Ask in Indonesian or English.

Needs the Space secrets `GEMINI_API_KEY` and `NASA_ADS_API` (and optionally `APP_PASSWORD`, `MODEL_GEMINI`).
