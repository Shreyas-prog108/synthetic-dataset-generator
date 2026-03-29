"""
parser.py
---------
Safe extraction, validation, and normalization of model-generated JSON.

The MiniMax API (like most LLMs) occasionally wraps JSON in markdown fences,
prepends apologies or preambles, or generates truncated/malformed arrays.
This module handles all of those cases gracefully without crashing.

Pipeline
~~~~~~~~
  raw text → extract_json_array() → [validate_item()] → [normalize_item()]
                                              ↓
                                    valid List[dict]
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------

REQUIRED_FIELDS: frozenset = frozenset({
    "id",
    "category",
    "difficulty",
    "scenario",
    "question",
    "context",
    "solution",
    "common_mistakes",
    "concepts_involved",
})

VALID_DIFFICULTIES: frozenset = frozenset({"easy", "medium", "hard"})

# Minimum character lengths to avoid vacuous / placeholder values
MIN_LENGTHS: Dict[str, int] = {
    "scenario":  30,
    "question":  15,
    "context":   20,
    "solution":  40,
    "category":   3,
}

# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_json_array(text: str) -> Optional[List[Dict[str, Any]]]:
    """
    Attempt to extract a JSON array from a (possibly noisy) model output string.

    Strategy order (stops at first success):
      1. Direct json.loads — works when output is clean
      2. Strip markdown fences (```json … ```) then parse
      3. Bracket-walk — find the outermost [ … ] and parse it
      4. Trailing-comma repair — fix the most common structural defect
      5. Object recovery — collect individual {...} objects if the array wrapper
         is broken (last resort; only yields partial results)

    Returns None if all strategies fail.
    """
    text = _extract_after_think(text)
    if not text:
        return None

    # Strategy 1: direct
    result, _ = _try_parse_array(text)
    if result is not None:
        return result

    # Strategy 2: strip markdown fences
    defenced = _strip_fences(text)
    if defenced and defenced != text:
        result, _ = _try_parse_array(defenced)
        if result is not None:
            return result

    # Strategy 3: bracket-walk to isolate the outermost array
    candidate, span = _extract_outer_array(text)
    if candidate:
        result, err = _try_parse_array(candidate)
        if result is not None:
            return result

        # Strategy 4: trailing-comma repair on the extracted candidate
        repaired = _repair_trailing_commas(candidate)
        result, _ = _try_parse_array(repaired)
        if result is not None:
            logger.debug("JSON repaired via trailing-comma fix")
            return result

    # Strategy 5: object recovery (array wrapper is broken)
    objects = _recover_objects(text)
    if objects:
        logger.warning(
            "Array wrapper missing; recovered %d individual objects", len(objects)
        )
        return objects

    logger.warning("All JSON extraction strategies failed")
    return None


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """
    Like extract_json_array but targets a single top-level object { … }.
    Used for the variation prompt which returns one item.
    """
    text = _extract_after_think(text)
    if not text:
        return None

    # Try direct parse
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            return data[0]
    except json.JSONDecodeError:
        pass

    # Strip fences
    defenced = _strip_fences(text)
    try:
        data = json.loads(defenced)
        if isinstance(data, dict):
            return data
    except (json.JSONDecodeError, TypeError):
        pass

    # Find outermost { … }
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start : i + 1]
                try:
                    data = json.loads(candidate)
                    if isinstance(data, dict):
                        return data
                except json.JSONDecodeError:
                    repaired = _repair_trailing_commas(candidate)
                    try:
                        data = json.loads(repaired)
                        if isinstance(data, dict):
                            return data
                    except json.JSONDecodeError:
                        pass
                break

    return None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_item(item: Any) -> Tuple[bool, str]:
    """
    Validate a single dataset item.

    Returns (True, "") on success or (False, reason) on failure.
    Intentionally returns a reason string — useful for debug logging.
    """
    if not isinstance(item, dict):
        return False, f"expected dict, got {type(item).__name__}"

    missing = REQUIRED_FIELDS - set(item.keys())
    if missing:
        return False, f"missing fields: {sorted(missing)}"

    diff = str(item.get("difficulty", "")).lower().strip()
    if diff not in VALID_DIFFICULTIES:
        return False, f"invalid difficulty '{diff}'"

    for field, min_len in MIN_LENGTHS.items():
        val = item.get(field, "")
        if not isinstance(val, str) or len(val.strip()) < min_len:
            return False, f"field '{field}' too short (got {len(str(val).strip())} chars)"

    if not isinstance(item.get("common_mistakes"), list):
        return False, "common_mistakes must be a list"
    if not isinstance(item.get("concepts_involved"), list):
        return False, "concepts_involved must be a list"

    if len(item.get("common_mistakes", [])) < 1:
        return False, "common_mistakes is empty"
    if len(item.get("concepts_involved", [])) < 2:
        return False, "concepts_involved has fewer than 2 entries"

    return True, ""


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------

def normalize_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Clean and canonicalise a validated item in-place (also returns it).

    - Regenerates id if not a valid UUID
    - Lower-cases difficulty
    - Strips whitespace from string fields
    - Ensures list items are strings
    """
    # Validate / regenerate UUID
    try:
        uuid.UUID(str(item.get("id", "")))
    except (ValueError, AttributeError):
        item["id"] = str(uuid.uuid4())

    item["difficulty"] = str(item.get("difficulty", "medium")).lower().strip()

    for field in ("id", "category", "scenario", "question", "context", "solution"):
        if isinstance(item.get(field), str):
            item[field] = item[field].strip()

    item["common_mistakes"]  = [
        str(x).strip() for x in item.get("common_mistakes",  []) if str(x).strip()
    ]
    item["concepts_involved"] = [
        str(x).strip() for x in item.get("concepts_involved", []) if str(x).strip()
    ]

    return item


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def parse_and_validate_batch(raw_text: str) -> List[Dict[str, Any]]:
    """
    One-call convenience: extract → validate → normalise.

    Parameters
    ----------
    raw_text : The raw string returned by MinimaxClient.complete()

    Returns
    -------
    List of valid, normalised items (may be shorter than requested if some
    items failed validation).
    """
    items = extract_json_array(raw_text)
    if items is None:
        logger.warning("Batch produced no parseable JSON; skipping")
        return []

    valid: List[Dict[str, Any]] = []
    skipped = 0

    for idx, item in enumerate(items):
        ok, reason = validate_item(item)
        if ok:
            valid.append(normalize_item(item))
        else:
            logger.info("Item %d invalid (%s) — skipped", idx, reason)
            skipped += 1

    if skipped:
        logger.info(
            "Batch parse: %d/%d items valid (%d skipped)",
            len(valid), len(items), skipped,
        )
    else:
        logger.debug("Batch parse: all %d items valid", len(valid))

    return valid


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_after_think(text: str) -> str:
    """
    For chain-of-thought models that emit <think>…</think> blocks:
      1. Strip all think blocks and return what remains (the actual answer).
      2. If nothing remains (model ran out of tokens inside the think block),
         fall back to searching the last think block's content for JSON.
    """
    stripped = re.sub(r"<think>[\s\S]*?</think>", "", text, flags=re.IGNORECASE).strip()
    if stripped:
        return stripped

    # Fallback: model output was entirely inside the think block.
    # Extract content of the last think block and use that.
    matches = re.findall(r"<think>([\s\S]*?)(?:</think>|$)", text, flags=re.IGNORECASE)
    if matches:
        return matches[-1].strip()
    return text


def _try_parse_array(text: str) -> Tuple[Optional[List], Optional[str]]:
    """Return (parsed_list, None) or (None, error_string)."""
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return data, None
        return None, f"top-level type was {type(data).__name__}, not list"
    except json.JSONDecodeError as exc:
        return None, str(exc)


def _strip_fences(text: str) -> str:
    """Remove ```json … ``` or ``` … ``` code fences."""
    pattern = r"```(?:json)?\s*([\s\S]*?)\s*```"
    matches = re.findall(pattern, text, re.DOTALL)
    if matches:
        # Return the longest extracted block (most likely to be complete)
        return max(matches, key=len).strip()
    return text


def _extract_outer_array(text: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """Walk characters to find the outermost balanced [ … ] array."""
    start = text.find("[")
    if start == -1:
        return None, None
    depth = 0
    for i, ch in enumerate(text[start:], start):
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1], (start, i)
    # Unbalanced — return what we have (may be truncated)
    return text[start:], (start, len(text))


def _repair_trailing_commas(text: str) -> str:
    """Remove trailing commas before ] or } (invalid in JSON, common in LLM output)."""
    return re.sub(r",\s*([}\]])", r"\1", text)


def _recover_objects(text: str) -> List[Dict[str, Any]]:
    """
    Last-resort: scan for standalone { … } objects in text and collect valid ones.
    Handles responses where the array wrapper [ ] is absent or broken.

    If an opening '{' has no matching '}', it is skipped so the scan continues
    past it rather than aborting — important for mixed valid/invalid content.
    """
    objects = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue

        # Find the matching closing brace
        depth     = 0
        found_end = -1
        for j in range(i, n):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    found_end = j
                    break

        if found_end == -1:
            # Unclosed brace — skip this '{' and keep scanning
            i += 1
            continue

        candidate = text[i : found_end + 1]
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                objects.append(data)
        except json.JSONDecodeError:
            repaired = _repair_trailing_commas(candidate)
            try:
                data = json.loads(repaired)
                if isinstance(data, dict):
                    objects.append(data)
            except json.JSONDecodeError:
                pass

        i = found_end + 1

    return objects
