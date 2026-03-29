"""
prompts.py
----------
Prompt templates for generating AI engineering problem datasets.

Design philosophy
~~~~~~~~~~~~~~~~~
* Concise preamble → fewer input tokens → lower cost.
* Explicit field-level constraints embedded directly in the prompt so the model
  doesn't need to infer them from a separate schema description.
* A rotating pool of seed examples is injected to break repetitive patterns
  when many batches are run sequentially.
* Category rotation is done externally (see generate_dataset.py) so each batch
  covers a diverse but targeted subset of the taxonomy.
"""

from __future__ import annotations

import random
from typing import List

# ---------------------------------------------------------------------------
# Taxonomy
# ---------------------------------------------------------------------------

ALL_CATEGORIES: List[str] = [
    "LLM Deployment",
    "RAG Pipeline",
    "GPU Inference",
    "Vector Database",
    "Scraping Pipeline",
    "Async Job Queue",
    "ML Training Pipeline",
    "Model Fine-tuning",
    "Embedding Generation",
    "Prompt Engineering",
    "LLM API Integration",
    "Distributed Training",
    "Model Quantization",
    "Inference Optimization",
    "Data Pipeline",
    "Evaluation & Benchmarking",
]

# ---------------------------------------------------------------------------
# Seed examples (injected randomly to break repetitive patterns)
# These are deliberately short — they show structure, not content.
# ---------------------------------------------------------------------------

_SEED_SNIPPETS: List[str] = [
    # RAG
    (
        '{"category":"RAG Pipeline","difficulty":"medium",'
        '"scenario":"A retrieval pipeline returns stale chunks after an index rebuild.",'
        '"question":"Why do semantic search results reflect outdated content?","...":"..."}'
    ),
    # GPU
    (
        '{"category":"GPU Inference","difficulty":"hard",'
        '"scenario":"vLLM OOM crash on a 24GB A10 while loading a 13B parameter model.",'
        '"question":"How do you calculate the minimum VRAM needed for a given model?","...":"..."}'
    ),
    # Training
    (
        '{"category":"ML Training Pipeline","difficulty":"easy",'
        '"scenario":"Loss NaN after 200 steps on a Transformer fine-tune.",'
        '"question":"What are the first three things to check when loss becomes NaN?","...":"..."}'
    ),
    # Async
    (
        '{"category":"Async Job Queue","difficulty":"medium",'
        '"scenario":"Celery workers silently drop tasks under high load.",'
        '"question":"How do you configure Celery visibility_timeout to prevent task loss?","...":"..."}'
    ),
    # Vector DB
    (
        '{"category":"Vector Database","difficulty":"hard",'
        '"scenario":"FAISS IVF index search accuracy drops to 40% after a large upsert.",'
        '"question":"When should you retrain a FAISS IVF index versus just adding new vectors?","...":"..."}'
    ),
]

# ---------------------------------------------------------------------------
# Inline schema shown in the prompt (trimmed for token efficiency)
# ---------------------------------------------------------------------------

_INLINE_SCHEMA = """\
Each object MUST contain exactly these keys (no extras):
  id                  : UUID v4 string
  category            : string — must be one of the categories listed above
  difficulty          : "easy" | "medium" | "hard"
  scenario            : string, 2–4 sentences describing a realistic engineering problem
  question            : string, one precise technical question about the scenario
  context             : string, include realistic error messages / stack traces / config
                        snippets / code (≥3 sentences or a short code block)
  solution            : string, correct detailed fix with explanation (4–7 sentences)
  common_mistakes     : array of 2–4 strings, each a typical wrong approach
  concepts_involved   : array of 3–6 strings, specific technologies / algorithms / concepts\
"""

# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def pick_categories(n: int = 4) -> List[str]:
    """
    Return a random sample of *n* categories from ALL_CATEGORIES.
    Called per-batch so each API call covers a different mix.
    """
    return random.sample(ALL_CATEGORIES, min(n, len(ALL_CATEGORIES)))


def build_generation_prompt(
    categories: List[str],
    num_examples: int,
    seed_count: int = 1,
    existing_scenarios: List[str] | None = None,
) -> str:
    """
    Build the user-turn prompt for a single generation batch.

    Parameters
    ----------
    categories          : List of category strings the model should draw from.
    num_examples        : Exact number of JSON objects to generate.
    seed_count          : How many seed snippets to inject as diversity hints (0–2).
    existing_scenarios  : Short descriptions of already-generated scenarios so the
                          model avoids repeating them.

    Returns
    -------
    A complete prompt string ready to pass to MinimaxClient.complete().
    """
    cat_str   = ", ".join(f'"{c}"' for c in categories)
    seeds_str = _build_seed_section(seed_count)
    avoid_str = _build_avoid_section(existing_scenarios)

    return f"""\
Generate exactly {num_examples} AI engineering problem-and-solution records.

CATEGORIES (use only these): {cat_str}
DIFFICULTY MIX: ~30% easy, ~40% medium, ~30% hard
OUTPUT FORMAT: A single valid JSON array — no markdown fences, no prose, no comments.

{_INLINE_SCHEMA}

Realism rules:
- Use real tool names: PyTorch, JAX, LangChain, LlamaIndex, vLLM, TGI, Triton,
  FAISS, Qdrant, Weaviate, Pinecone, Celery, Redis, RabbitMQ, Ray, DeepSpeed,
  Hugging Face, W&B, MLflow, Scrapy, Playwright, etc.
- context MUST include at least one of: error message, stack trace, config snippet,
  or short code block that makes the scenario concrete and searchable.
- solution MUST be technically correct and actionable.
- Every id must be a unique UUID v4 (format: xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx).

{avoid_str}{seeds_str}\
Return ONLY the JSON array. First character: '['.  Last character: ']'."""


def build_variation_prompt(
    existing_scenario: str,
    target_category:   str,
    target_difficulty: str,
) -> str:
    """
    Prompt to generate a SINGLE variant of a known scenario.
    Used as a fallback when a category is under-represented.
    """
    return f"""\
Generate ONE AI engineering problem record as a JSON object (not an array).
Base it loosely on this scenario for inspiration, but make it clearly distinct:

\"\"\"{existing_scenario}\"\"\"

Target category : {target_category}
Target difficulty: {target_difficulty}

{_INLINE_SCHEMA}

Return ONLY the JSON object. First character: '{{'.  Last character: '}}'."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_avoid_section(existing_scenarios: List[str] | None) -> str:
    """
    Build a prompt section listing already-generated scenario summaries so the
    model avoids repeating them.
    """
    if not existing_scenarios:
        return ""
    lines = "\n".join(f"  - {s}" for s in existing_scenarios)
    return (
        f"ALREADY GENERATED — do NOT repeat or closely paraphrase these scenarios:\n"
        f"{lines}\n\n"
    )


def _build_seed_section(count: int) -> str:
    if count <= 0:
        return ""
    samples = random.sample(_SEED_SNIPPETS, min(count, len(_SEED_SNIPPETS)))
    lines   = "\n".join(f"  {s}" for s in samples)
    return (
        f"EXAMPLES of the expected structure (abbreviated — do NOT copy, "
        f"generate fresh content):\n{lines}\n\n"
    )
