# AI Engineering Dataset Generator

A production-ready Python tool that uses the **MiniMax API** to generate large
synthetic datasets of AI engineering problems and solutions, stored in JSONL format.

---

## Connect

[![Twitter](https://img.shields.io/badge/Twitter-@Shreyas_pandeyy-1DA1F2?style=flat&logo=twitter)](https://x.com/Shreyas_pandeyy)
[![GitHub](https://img.shields.io/badge/GitHub-shreyas--prog108-333?style=flat&logo=github)](https://github.com/shreyas-prog108)

---

## Quick Start

```bash
# 1 — Clone / copy the project
cd dataset_generator

# 2 — Install dependencies
pip install -r requirements.txt

# 3 — Set credentials
export MINIMAX_API_KEY="your_api_key_here"
export MINIMAX_GROUP_ID="your_group_id_here"

# 4 — Run a small test (10 batches × 12 examples = up to 120 records)
python generate_dataset.py --batches 10 --output output/test.jsonl

# 5 — Full $30-budget run (see cost guide below)
python generate_dataset.py --batches 600 --output output/ai_engineering.jsonl
```

---

## Project Structure

```
dataset_generator/
├── minimax_client.py   # MiniMax HTTP client with retry / backoff
├── prompts.py          # Prompt templates and category taxonomy
├── parser.py           # Safe JSON extraction, validation, normalisation
├── dataset_writer.py   # Append-only JSONL writer with deduplication
├── generate_dataset.py # CLI entry point and orchestration loop
├── requirements.txt
└── README.md
```

---

## Getting MiniMax Credentials

1. Sign up at <https://www.minimaxi.com> (or <https://platform.minimaxi.com>)
2. Go to **API Keys** → create a key → copy it as `MINIMAX_API_KEY`
3. Go to **Account Settings** → copy the **Group ID** as `MINIMAX_GROUP_ID`

---

## CLI Reference

```
python generate_dataset.py [OPTIONS]
```

| Flag | Default | Description |
|---|---|---|
| `--batches / -b` | `50` | Number of API calls to make |
| `--examples-per-batch / -e` | `12` | Items requested per call (max 15) |
| `--categories-per-batch / -c` | `4` | Categories included per prompt |
| `--output / -o` | `output/ai_engineering_dataset.jsonl` | JSONL output path |
| `--model` | `abab6.5s-chat` | MiniMax model name |
| `--temperature` | `0.85` | Sampling temperature (0.6–1.0) |
| `--api-key` | env `MINIMAX_API_KEY` | Override env var |
| `--group-id` | env `MINIMAX_GROUP_ID` | Override env var |
| `--dry-run` | off | Print prompt + cost estimate, no API calls |
| `--export-json PATH` | off | Convert JSONL → JSON array after generation |
| `--verbose / -v` | off | Enable DEBUG logging |

---

## Cost Efficiency Guide

### How batching affects cost

Each API call has a **fixed overhead** (TCP handshake, auth, scheduler latency).
Requesting more examples per call spreads that overhead across more records.

| examples-per-batch | approx input tokens | approx output tokens | cost/batch | cost/example |
|---|---|---|---|---|
| 5 | ~900 | ~1,400 | ~$0.018 | ~$0.0037 |
| 10 | ~900 | ~2,800 | ~$0.030 | ~$0.0030 |
| **12** (default) | **~900** | **~3,360** | **~$0.034** | **~$0.0028** |
| 15 | ~900 | ~4,200 | ~$0.041 | ~$0.0027 |

> Numbers based on `abab6.5s-chat` at ~$0.008 / 1K tokens.
> Actual pricing: verify on the MiniMax pricing page.

### Recommended budgets

| Budget | Batches (×12) | Est. records | Est. cost |
|---|---|---|---|
| $5 | 150 | ~1,800 | ~$5.10 |
| $10 | 300 | ~3,600 | ~$10.20 |
| **$30** | **600–700** | **~7,200–8,400** | **~$27–32** |

### Tuning tips

* **`--examples-per-batch 15`** is the sweet spot for `abab6.5s-chat` (stays
  safely under the 4096-token output limit while maximising yield).
* Raise **`--temperature 0.9`** when you notice repetitive scenarios across batches.
* Lower **`--temperature 0.7`** if JSON parsing failures spike (more deterministic
  output = better JSON compliance).
* Use **`--categories-per-batch 6`** to get wider coverage per call.

---

## Output Format

Each line in the JSONL file is one JSON object:

```json
{
  "id":               "3f8a2d1c-4b5e-4a6f-9c0d-7e8f9a0b1c2d",
  "category":         "RAG Pipeline",
  "difficulty":       "medium",
  "scenario":         "A production RAG system using LangChain and FAISS returns ...",
  "question":         "Why do cosine similarity scores drop after replacing the ...",
  "context":          "Error log:\nFAISSError: index is not trained\n...",
  "solution":         "The root cause is that a new FAISS IndexIVFFlat requires ...",
  "common_mistakes":  ["Forgetting to call index.train()", "Using L2 distance ..."],
  "concepts_involved": ["FAISS IVF index", "Approximate Nearest Neighbour", ...]
}
```

### Converting to JSON array (for tools that need it)

```bash
python generate_dataset.py --export-json output/dataset.json
# or after the fact:
python -c "
from dataset_writer import jsonl_to_json_array
jsonl_to_json_array('output/ai_engineering_dataset.jsonl', 'output/dataset.json')
"
```

---

## Resume Behaviour

The generator writes a sidecar file `<output>.state.json` after every completed
batch.  If the process is killed or crashes, simply **re-run the same command**
and it will skip all completed batches automatically.

```bash
# Run interrupted at batch 143 — just re-run:
python generate_dataset.py --batches 600 --output output/ai_engineering.jsonl
# → "State loaded: 143 batches already done …"
```

---

## Deduplication

Items are deduplicated using a SHA-256 hash of the lower-cased
`scenario + question` text.  The hash set is rebuilt from the output file on
startup so duplicates are rejected even across separate runs.

---

## Categories

The generator draws from 16 AI engineering categories:

- LLM Deployment  
- RAG Pipeline  
- GPU Inference  
- Vector Database  
- Scraping Pipeline  
- Async Job Queue  
- ML Training Pipeline  
- Model Fine-tuning  
- Embedding Generation  
- Prompt Engineering  
- LLM API Integration  
- Distributed Training  
- Model Quantization  
- Inference Optimization  
- Data Pipeline  
- Evaluation & Benchmarking  

Four are randomly selected per batch to ensure diverse coverage across runs.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ValueError: MINIMAX_API_KEY not found` | Env var not set | `export MINIMAX_API_KEY=...` |
| High parse failure rate | Model output too long | Lower `--examples-per-batch` to 10 |
| Lots of duplicate skips | Temperature too low | Raise `--temperature` to 0.9 |
| 429 errors | Rate limit hit | Reduce `--batches` per run; built-in backoff handles short bursts |
| Empty `common_mistakes` | Occasional model quirk | Items are automatically skipped by validator; no action needed |
