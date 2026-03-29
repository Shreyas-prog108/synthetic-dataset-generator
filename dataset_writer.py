"""
dataset_writer.py
-----------------
Incremental JSONL writer with in-memory deduplication and crash-safe append.

Design notes
~~~~~~~~~~~~
* JSONL (one JSON object per line) is append-friendly: every successful batch
  is flushed immediately, so a crash loses at most the current in-flight batch.
* Deduplication uses a 16-hex-char SHA-256 prefix of the lower-cased
  (scenario + question) string.  This catches near-duplicate generations
  without needing expensive embedding comparisons.
* On startup the writer re-reads the output file (if it exists) to rebuild the
  seen-hashes set — enabling seamless resume across runs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from typing import Any, Dict, FrozenSet, Iterator, List, Set

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hash helper
# ---------------------------------------------------------------------------

def _dedup_hash(item: Dict[str, Any]) -> str:
    """
    16-char deduplication fingerprint.

    Uses the lower-cased concatenation of scenario + question because those
    two fields together uniquely identify the *problem being posed*, even if
    solution wording differs slightly between batches.
    """
    text = (
        item.get("scenario", "") + " " + item.get("question", "")
    ).lower().strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

class DatasetWriter:
    """
    Append-only JSONL writer with deduplication.

    Usage
    -----
    ::

        writer = DatasetWriter("output/dataset.jsonl")
        written = writer.write_batch(items)   # returns int
        total   = writer.total_written        # cumulative count

    The file is flushed and closed after each write_batch() call so data is
    never buffered in memory when the process might crash.
    """

    def __init__(self, output_path: str) -> None:
        self.output_path = output_path
        self._seen_hashes: Set[str] = set()
        self.total_written: int = 0

        # Ensure output directory exists
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

        self._load_existing()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def write_batch(self, items: List[Dict[str, Any]]) -> int:
        """
        Append non-duplicate items to the JSONL file.

        Parameters
        ----------
        items : List of validated, normalised dicts to write.

        Returns
        -------
        Number of items actually written (≤ len(items)).
        """
        if not items:
            return 0

        written = 0
        with open(self.output_path, "a", encoding="utf-8") as fh:
            for item in items:
                h = _dedup_hash(item)
                if h in self._seen_hashes:
                    logger.debug("Duplicate skipped: id=%s", item.get("id", "?"))
                    continue
                self._seen_hashes.add(h)
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
                written += 1

            fh.flush()
            os.fsync(fh.fileno())   # Force OS-level write to disk

        self.total_written += written

        if written:
            logger.debug("Wrote %d items (total so far: %d)", written, self.total_written)

        return written

    def iter_records(self) -> Iterator[Dict[str, Any]]:
        """
        Iterate over all records currently in the file (for post-processing).
        Does not load everything into memory at once.
        """
        if not os.path.exists(self.output_path):
            return
        with open(self.output_path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    logger.warning(
                        "Malformed JSON at line %d in %s — skipping",
                        lineno, self.output_path,
                    )

    @property
    def unique_count(self) -> int:
        """Number of unique hashes seen (== total deduplicated records on disk)."""
        return len(self._seen_hashes)

    # ------------------------------------------------------------------
    # Resume support
    # ------------------------------------------------------------------

    def _load_existing(self) -> None:
        """
        Re-read an existing output file to rebuild the dedup set.
        Called once at construction time; keeps resume transparent to callers.
        """
        if not os.path.exists(self.output_path):
            logger.debug("No existing output file found; starting fresh")
            return

        count = 0
        for record in self.iter_records():
            h = _dedup_hash(record)
            self._seen_hashes.add(h)
            count += 1

        if count:
            self.total_written = count
            logger.info(
                "Resuming: loaded %d existing records from '%s'",
                count, self.output_path,
            )


# ---------------------------------------------------------------------------
# Utility: convert JSONL → JSON array (for downstream consumers)
# ---------------------------------------------------------------------------

def jsonl_to_json_array(jsonl_path: str, json_path: str) -> int:
    """
    Read a JSONL file and write a pretty-printed JSON array.
    Returns the number of records written.

    Useful for exporting to tools that don't understand JSONL.
    """
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=2, ensure_ascii=False)

    return len(records)
