# Product Deduplication – Zap Home Assignment

## Problem
Given a product list with duplicate entries and inconsistent naming (e.g. "Samsung Galaxy S23" and "סמסונג גלקסי S23"), the goal is to identify duplicates and surface the lowest price for each product.

## Solution
Two approaches are implemented, selectable at runtime:

**Mode 1 – Embeddings (fast, free)**
Uses a multilingual sentence-transformers model to encode product names into vectors. Cosine similarity is computed between all pairs, and products above a threshold (0.85) are grouped as duplicates. The lowest price is kept per group.

**Mode 2 – LLM (accurate)**
Sends the entire product list in a single prompt to Gemini. The model identifies duplicates across languages and spelling variations, and returns a deduplicated JSON with the lowest price per product. Requires a valid Gemini API key.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env  # Add your GEMINI_API_KEY
python solution.py
```

## Tradeoffs
| | Embeddings | LLM |
|---|---|---|
| Speed | Fast | Slower |
| Cost | Free | API quota |
| Cross-language accuracy | Partial | High |
| API dependency | None | Required |