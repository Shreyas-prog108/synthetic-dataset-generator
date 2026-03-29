"""
generate_dataset.py
-------------------
Main entry point for the AI engineering problem dataset generator.

Usage examples
~~~~~~~~~~~~~~
Basic run (50 batches × 12 examples = up to 600 examples):
    python generate_dataset.py

Custom parameters:
    python generate_dataset.py --batches 200 --examples-per-batch 15 --output data/ai_problems.jsonl

Resume an interrupted run (state is tracked automatically):
    python generate_dataset.py --batches 200 --output data/ai_problems.jsonl

Dry-run (print first prompt, estimate cost, do NOT call API):
    python generate_dataset.py --dry-run

Export JSONL → JSON array when done:
    python generate_dataset.py --export-json data/ai_problems.json

Architecture
~~~~~~~~~~~~
* A sidecar file <output>.state.json tracks completed batch indices so that
  re-running the script skips batches that were already finished.
* After each batch the JSONL file is flushed to disk — a crash loses at most
  the current in-flight batch.
* Token usage and estimated cost are accumulated and printed at the end.
"""

from __future__ import annotations

import argparse
import random
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Set

# ---------------------------------------------------------------------------
# Third-party imports (installed via requirements.txt)
# ---------------------------------------------------------------------------
try:
    from tqdm import tqdm
except ImportError:
    print("tqdm not found.  Run:  pip install tqdm")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Local imports
# ---------------------------------------------------------------------------
from minimax_client import MinimaxClient, CompletionResult, CreditExhaustedException
from prompts       import build_generation_prompt, pick_categories, ALL_CATEGORIES
from parser        import parse_and_validate_batch, extract_json_object, validate_item, normalize_item
from dataset_writer import DatasetWriter, jsonl_to_json_array

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False) -> None:
    level  = logging.DEBUG if verbose else logging.INFO
    fmt    = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"
    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)
    # Silence noisy libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# State file helpers  (crash-safe resume)
# ---------------------------------------------------------------------------

class RunState:
    """
    Lightweight JSON sidecar that tracks which batch indices are done.

    File format::

        {
          "completed_batches": [0, 1, 2, …],
          "total_tokens_used": 123456,
          "estimated_cost_usd": 0.987
        }
    """

    def __init__(self, state_path: str) -> None:
        self.state_path      = state_path
        self.completed: Set[int] = set()
        self.total_tokens    = 0
        self.estimated_cost  = 0.0
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.completed     = set(data.get("completed_batches", []))
            self.total_tokens  = data.get("total_tokens_used",   0)
            self.estimated_cost = data.get("estimated_cost_usd", 0.0)
            if self.completed:
                logger.info(
                    "State loaded: %d batches already done, "
                    "%.4f USD spent so far.",
                    len(self.completed), self.estimated_cost,
                )
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Could not read state file (%s); starting fresh.", exc)

    def mark_done(self, batch_idx: int, result: CompletionResult) -> None:
        self.completed.add(batch_idx)
        self.total_tokens   += result.total_tokens
        self.estimated_cost += result.estimated_cost_usd
        self._save()

    def is_done(self, batch_idx: int) -> bool:
        return batch_idx in self.completed

    def _save(self) -> None:
        tmp = self.state_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "completed_batches": sorted(self.completed),
                        "total_tokens_used": self.total_tokens,
                        "estimated_cost_usd": round(self.estimated_cost, 6),
                    },
                    fh,
                    indent=2,
                )
            os.replace(tmp, self.state_path)   # atomic rename
        except OSError as exc:
            logger.warning("Could not save state file: %s", exc)


# ---------------------------------------------------------------------------
# Core generation loop
# ---------------------------------------------------------------------------

def run_generation(
    client:            MinimaxClient,
    writer:            DatasetWriter,
    state:             RunState,
    num_batches:       int,
    examples_per_batch: int,
    categories_per_batch: int,
    temperature:       float,
    dry_run:           bool,
    avoid_sample_size: int = 30,
) -> None:
    """
    Main loop: iterate over batch indices, skip done ones, call API, parse,
    write, update state.

    avoid_sample_size : how many existing scenario summaries to inject into each
                        prompt so the model generates fresh content.
    """

    # ---- Dry-run: show first prompt and cost estimate then exit -----------
    if dry_run:
        cats   = pick_categories(categories_per_batch)
        prompt = build_generation_prompt(cats, examples_per_batch)
        approx_input_tokens  = len(prompt) // 4   # rough tiktoken approximation
        approx_output_tokens = examples_per_batch * 280
        cost_per_batch = (approx_input_tokens + approx_output_tokens) * 0.008 / 1000
        total_cost     = cost_per_batch * num_batches

        print("\n" + "=" * 70)
        print("DRY RUN — no API calls will be made")
        print("=" * 70)
        print(f"\nSample prompt ({len(prompt)} chars):\n")
        print(prompt[:2000])
        if len(prompt) > 2000:
            print(f"\n... [{len(prompt) - 2000} more chars] ...")
        print("\n" + "=" * 70)
        print(f"Estimated tokens per batch : ~{approx_input_tokens + approx_output_tokens:,}")
        print(f"Estimated cost per batch   : ~${cost_per_batch:.4f}")
        print(f"Estimated total cost       : ~${total_cost:.2f} for {num_batches} batches")
        print(f"Estimated max new examples : {num_batches * examples_per_batch:,}")
        print("=" * 70 + "\n")
        return

    # ---- Already-completed batches (resume) ------------------------------
    already_done = len([i for i in range(num_batches) if state.is_done(i)])
    if already_done:
        logger.info("Skipping %d already-completed batches.", already_done)

    batches_to_run = [i for i in range(num_batches) if not state.is_done(i)]
    if not batches_to_run:
        logger.info("All %d batches are already done!  Nothing to do.", num_batches)
        return

    # ---- Load existing scenarios to guide diversity ------------------------
    _existing_scenarios: list[str] = []
    if writer is not None and writer.total_written > 0:
        for rec in writer.iter_records():
            s = rec.get("scenario", "").strip()
            if s:
                _existing_scenarios.append(s)
        logger.info(
            "Loaded %d existing scenario summaries for diversity guidance.",
            len(_existing_scenarios),
        )

    # ---- Progress bar -------------------------------------------------------
    pbar = tqdm(
        total=len(batches_to_run),
        desc="Generating",
        unit="batch",
        dynamic_ncols=True,
        colour="green",
        leave=True,
    )

    failed_batches = 0

    for batch_idx in batches_to_run:
        cats   = pick_categories(categories_per_batch)
        # Sample a subset of existing scenarios to avoid repetition
        sampled = (
            random.sample(_existing_scenarios, min(avoid_sample_size, len(_existing_scenarios)))
            if _existing_scenarios else None
        )
        prompt = build_generation_prompt(
            cats,
            examples_per_batch,
            seed_count=1 if batch_idx % 3 == 0 else 0,
            existing_scenarios=sampled,
        )

        try:
            # ---- API call -----------------------------------------------
            result = client.complete(
                prompt      = prompt,
                max_tokens  = 16384,
                temperature = temperature,
            )

            # ---- Parse + validate -----------------------------------------
            items = parse_and_validate_batch(result.content)

            # ---- Write to disk (crash-safe) --------------------------------
            written = writer.write_batch(items)

            # ---- Update state ---------------------------------------------
            state.mark_done(batch_idx, result)

            # ---- Progress bar update --------------------------------------
            pbar.set_postfix({
                "written":    writer.total_written,
                "this_batch": written,
                "tokens":     f"{state.total_tokens:,}",
                "cost_usd":   f"${state.estimated_cost:.3f}",
            })
            pbar.update(1)

            logger.debug(
                "Batch %d/%d: wrote %d/%d items  (tokens=%d, cost=%.4f)",
                batch_idx + 1, num_batches,
                written, len(items),
                result.total_tokens, result.estimated_cost_usd,
            )

        except CreditExhaustedException as exc:
            # ---------------------------------------------------------------
            # API credits exhausted — stop the entire run immediately.
            # All data written so far is safe.  Re-run after topping up.
            # ---------------------------------------------------------------
            pbar.close()
            print("\n" + "!" * 60)
            print("  CREDITS EXHAUSTED — stopping generation cleanly.")
            print(f"  {exc}")
            print("  All data written so far is safe on disk.")
            print("  Top up your MiniMax balance, then re-run the same command")
            print("  to resume from where you left off.")
            print("!" * 60)
            _print_summary(writer, state, failed_batches)
            return

        except RuntimeError as exc:
            # All retries exhausted on a transient error — log and continue
            logger.error("Batch %d failed after all retries: %s", batch_idx, exc)
            failed_batches += 1
            pbar.update(1)

        except KeyboardInterrupt:
            pbar.close()
            logger.warning("\nInterrupted by user. Progress saved; re-run to resume.")
            _print_summary(writer, state, failed_batches)
            return

    pbar.close()
    _print_summary(writer, state, failed_batches)


def _print_summary(writer: "DatasetWriter", state: "RunState", failed_batches: int) -> None:
    """Print the end-of-run summary table."""
    print("\n" + "=" * 60)
    print("  Generation complete")
    print(f"  Total records on disk   : {writer.total_written:,}")
    print(f"  Total tokens consumed   : {state.total_tokens:,}")
    print(f"  Estimated cost          : ${state.estimated_cost:.4f} USD")
    print(f"  Failed batches          : {failed_batches}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="generate_dataset",
        description=(
            "Generate a synthetic AI engineering problem dataset "
            "using the MiniMax API."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    p.add_argument(
        "--batches", "-b",
        type=int,
        default=375,
        help=(
            "Number of API calls to make. "
            "Total examples ≈ batches × examples-per-batch. "
            "375 batches × 12 examples = 4,500 examples (≈5 hours at default rate)."
        ),
    )
    p.add_argument(
        "--examples-per-batch", "-e",
        type=int,
        default=12,
        metavar="N",
        help=(
            "Examples to request per API call. "
            "Keep ≤15 to stay inside the 4096-token output limit. "
            "Higher values = fewer calls but higher per-call cost."
        ),
    )
    p.add_argument(
        "--categories-per-batch", "-c",
        type=int,
        default=4,
        metavar="N",
        help="Number of categories to include in each prompt (diverse sampling).",
    )
    p.add_argument(
        "--output", "-o",
        type=str,
        default="output/ai_engineering_dataset.jsonl",
        help="Path for the JSONL output file.",
    )
    p.add_argument(
        "--model",
        type=str,
        default="MiniMax-M2.5",
        help=(
            "MiniMax model to use. "
            "'MiniMax-M2.5' is recommended; 'MiniMax-M2' is cheapest."
        ),
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=0.85,
        help="Sampling temperature (0.6–1.0 recommended for creative diversity).",
    )
    p.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="MiniMax API key (overrides MINIMAX_API_KEY env var).",
    )
    p.add_argument(
        "--group-id",
        type=str,
        default=None,
        help="MiniMax Group ID (overrides MINIMAX_GROUP_ID env var).",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Show prompt and cost estimate; make no API calls.",
    )
    p.add_argument(
        "--export-json",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "After generation, convert the JSONL output to a pretty-printed "
            "JSON array and write it to PATH."
        ),
    )
    p.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )

    return p


def main() -> None:
    args = build_parser().parse_args()
    setup_logging(args.verbose)

    # ---- Validate argument ranges -----------------------------------------
    if args.examples_per_batch < 1 or args.examples_per_batch > 20:
        logger.error("--examples-per-batch must be between 1 and 20.")
        sys.exit(1)
    if args.batches < 1:
        logger.error("--batches must be ≥ 1.")
        sys.exit(1)
    if args.categories_per_batch > len(ALL_CATEGORIES):
        args.categories_per_batch = len(ALL_CATEGORIES)

    output_path = args.output
    state_path  = output_path + ".state.json"

    # ---- Dry run skips client / writer initialisation ----------------------
    if args.dry_run:
        run_generation(
            client=None,  # type: ignore[arg-type]
            writer=None,  # type: ignore[arg-type]
            state=None,   # type: ignore[arg-type]
            num_batches=args.batches,
            examples_per_batch=args.examples_per_batch,
            categories_per_batch=args.categories_per_batch,
            temperature=args.temperature,
            dry_run=True,
        )
        sys.exit(0)

    # ---- Initialise components --------------------------------------------
    try:
        client = MinimaxClient(
            api_key  = args.api_key,
            group_id = args.group_id,
            model    = args.model,
        )
    except ValueError as exc:
        logger.error("Failed to initialise API client: %s", exc)
        sys.exit(1)

    writer = DatasetWriter(output_path)
    state  = RunState(state_path)

    logger.info(
        "Starting: %d batches × %d examples = up to %d records. "
        "Output: %s",
        args.batches,
        args.examples_per_batch,
        args.batches * args.examples_per_batch,
        output_path,
    )

    # ---- Main generation loop ---------------------------------------------
    run_generation(
        client=client,
        writer=writer,
        state=state,
        num_batches=args.batches,
        examples_per_batch=args.examples_per_batch,
        categories_per_batch=args.categories_per_batch,
        temperature=args.temperature,
        dry_run=False,
    )

    # ---- Optional: export JSONL → JSON array ------------------------------
    if args.export_json:
        if not os.path.exists(output_path):
            logger.warning("Output file not found; skipping JSON export.")
        else:
            count = jsonl_to_json_array(output_path, args.export_json)
            logger.info("Exported %d records to %s", count, args.export_json)


if __name__ == "__main__":
    main()
