"""
minimax_client.py
-----------------
Low-level HTTP client for the MiniMax Chat Completion API.

Handles:
  - Authentication via Bearer token + GroupId query param
  - Exponential backoff with jitter for 429 / 5xx / timeout errors
  - Immediate stop on credit-exhaustion errors (402, insufficient_balance, quota)
  - Clean extraction of text content from the response envelope
  - Token-usage reporting so callers can track spend

Environment variables (or pass directly to constructor):
  MINIMAX_API_KEY   - your MiniMax API key
  MINIMAX_GROUP_ID  - your MiniMax Group / Org ID
"""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass
from typing import Optional
import dotenv
import requests


logger = logging.getLogger(__name__)
dotenv.load_dotenv()  # Load environment variables from .env file if present

# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class CreditExhaustedException(Exception):
    """
    Raised when the MiniMax API signals that the account has no remaining
    credits or quota.

    The main generation loop catches this and stops immediately with a clear
    message. There is no point retrying because every subsequent call will
    fail the same way. All data written so far is safe on disk and the run
    can be resumed once the account is topped up.
    """
    pass


# ---------------------------------------------------------------------------
# Keywords that indicate a credit/quota problem in a response body.
# MiniMax uses different wording across API versions — we check all of them.
# ---------------------------------------------------------------------------

_CREDIT_ERROR_PHRASES = (
    "insufficient_balance",
    "insufficient balance",
    "quota exceeded",
    "quota_exceeded",
    "out of credits",
    "no credits",
    "account balance",
    "recharge",
    "top up",
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CompletionResult:
    """Wraps the raw text response plus token usage for cost tracking."""
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

    @property
    def estimated_cost_usd(self) -> float:
        """
        Rough estimate based on MiniMax abab6.5s-chat public pricing.
        Update the rate constants below if pricing changes.
        """
        INPUT_RATE  = 0.008 / 1_000   # $ per input token
        OUTPUT_RATE = 0.008 / 1_000   # $ per output token
        return (self.prompt_tokens * INPUT_RATE
                + self.completion_tokens * OUTPUT_RATE)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class MinimaxClient:
    """
    Thread-safe (uses a requests.Session) client for MiniMax v2 chat endpoint.

    Parameters
    ----------
    api_key:          MiniMax API key (falls back to MINIMAX_API_KEY env var)
    group_id:         MiniMax Group ID (falls back to MINIMAX_GROUP_ID env var)
    model:            Model name; "abab6.5s-chat" is cheapest with good quality
    base_url:         Override the API base URL (useful for testing / proxies)
    max_retries:      How many times to retry on transient errors
    initial_backoff:  Starting back-off in seconds (doubles each retry)
    max_backoff:      Cap on back-off duration in seconds
    timeout:          HTTP request timeout in seconds
    """

    DEFAULT_BASE_URL = "https://api.minimax.io/v1/text/chatcompletion_v2"
    DEFAULT_MODEL    = "MiniMax-M2.5"

    def __init__(
        self,
        api_key:         Optional[str] = None,
        group_id:        Optional[str] = None,
        base_url:        str   = DEFAULT_BASE_URL,
        model:           str   = DEFAULT_MODEL,
        max_retries:     int   = 6,
        initial_backoff: float = 4.0,
        max_backoff:     float = 120.0,
        timeout:         int   = 180,
    ) -> None:
        self.api_key  =os.environ.get("MINIMAX_API_KEY",  "")
        self.group_id = os.environ.get("MINIMAX_GROUP_ID", "")

        if not self.api_key:
            raise ValueError(
                "MiniMax API key not found. "
                "Set MINIMAX_API_KEY environment variable or pass api_key=."
            )
        if not self.group_id:
            logger.info(
                "MINIMAX_GROUP_ID not set — omitting GroupId query param "
                "(required only for older MiniMax models)."
            )

        self.base_url        = base_url
        self.model           = model
        self.max_retries     = max_retries
        self.initial_backoff = initial_backoff
        self.max_backoff     = max_backoff
        self.timeout         = timeout

        # Reuse TCP connections across calls
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type":  "application/json",
        })

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def complete(
        self,
        prompt:       str,
        max_tokens:   int   = 16384,
        temperature:  float = 0.85,
        system_msg:   Optional[str] = None,
    ) -> CompletionResult:
        """
        Send a single-turn chat completion request.

        Returns
        -------
        CompletionResult with .content (the text) and token usage info.

        Raises
        ------
        CreditExhaustedException  if the account has no remaining credits.
                                  Caller must stop generation immediately.
        RuntimeError              if all retries exhausted on transient errors.
        ValueError                if the response payload is structurally bad.
        """
        messages = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model":       self.model,
            "messages":    messages,
            "max_tokens":  max_tokens,
            "temperature": temperature,
        }

        url = f"{self.base_url}?GroupId={self.group_id}" if self.group_id else self.base_url
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries):
            try:
                logger.debug("POST %s  attempt=%d", url, attempt + 1)
                resp = self._session.post(url, json=payload, timeout=self.timeout)

                # ----------------------------------------------------------
                # 402 Payment Required — definitive credit exhaustion signal
                # ----------------------------------------------------------
                if resp.status_code == 402:
                    raise CreditExhaustedException(
                        f"MiniMax returned HTTP 402 (Payment Required). "
                        f"Your account credits are exhausted. "
                        f"Top up at platform.minimaxi.com then re-run to resume. "
                        f"Body: {resp.text[:300]}"
                    )

                # ----------------------------------------------------------
                # 400 / 403 — check body for credit keywords before giving up
                # ----------------------------------------------------------
                if resp.status_code in (400, 403):
                    if self._body_has_credit_error(resp.text):
                        raise CreditExhaustedException(
                            f"HTTP {resp.status_code} with credit/quota error. "
                            f"Top up your balance then re-run to resume. "
                            f"Body: {resp.text[:300]}"
                        )
                    # Not a credit error — raise as a normal HTTP error
                    resp.raise_for_status()

                # ----------------------------------------------------------
                # 429 — usually rate-limit, but could also be quota exhaustion
                # ----------------------------------------------------------
                if resp.status_code == 429:
                    if self._body_has_credit_error(resp.text):
                        raise CreditExhaustedException(
                            f"HTTP 429 with credit/quota error. "
                            f"Top up your balance then re-run to resume. "
                            f"Body: {resp.text[:300]}"
                        )
                    wait = self._backoff(attempt, extra_jitter=5.0)
                    logger.warning("Rate-limited (429). Waiting %.1fs ...", wait)
                    time.sleep(wait)
                    continue

                # ----------------------------------------------------------
                # 5xx — transient server error, retry with backoff
                # ----------------------------------------------------------
                if resp.status_code >= 500:
                    wait = self._backoff(attempt)
                    logger.warning(
                        "Server error %d. Waiting %.1fs ...", resp.status_code, wait
                    )
                    time.sleep(wait)
                    continue

                # ----------------------------------------------------------
                # Any other 4xx — non-retryable, raise immediately
                # ----------------------------------------------------------
                resp.raise_for_status()

                # ----------------------------------------------------------
                # 200 OK — parse the response, but also scan the body for
                # credit errors disguised as a 200 (some API versions do this)
                # ----------------------------------------------------------
                data   = resp.json()
                self._check_200_body_for_credit_error(data)
                return self._parse_response(data)

            except CreditExhaustedException:
                raise   # Always propagate immediately — never swallow

            except requests.exceptions.Timeout as exc:
                wait = self._backoff(attempt)
                logger.warning("Timeout on attempt %d. Waiting %.1fs ...", attempt + 1, wait)
                last_exc = exc
                time.sleep(wait)

            except requests.exceptions.ConnectionError as exc:
                wait = self._backoff(attempt)
                logger.warning(
                    "Connection error on attempt %d: %s. Waiting %.1fs ...",
                    attempt + 1, exc, wait,
                )
                last_exc = exc
                time.sleep(wait)

            except (ValueError, requests.exceptions.HTTPError):
                raise   # Surface immediately — retrying won't help

        raise RuntimeError(
            f"MiniMax API call failed after {self.max_retries} retries. "
            f"Last exception: {last_exc}"
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _body_has_credit_error(body: str) -> bool:
        """Return True if the response body text mentions a credit/quota problem."""
        body_lower = body.lower()
        return any(phrase in body_lower for phrase in _CREDIT_ERROR_PHRASES)

    @staticmethod
    def _check_200_body_for_credit_error(data: dict) -> None:
        """
        Some MiniMax API versions return HTTP 200 but embed an error in the
        body (e.g. base_resp.status_msg = "insufficient_balance", or an
        "error" key). Raise CreditExhaustedException if detected.
        """
        # Older MiniMax envelope style
        base_resp = data.get("base_resp", {})
        if isinstance(base_resp, dict):
            status_code = base_resp.get("status_code", 0)
            status_msg  = base_resp.get("status_msg", "")
            msg_lower   = str(status_msg).lower()
            if any(phrase in msg_lower for phrase in _CREDIT_ERROR_PHRASES):
                raise CreditExhaustedException(
                    f"HTTP 200 but body signals credit error: "
                    f"'{status_msg}'. "
                    f"Top up your balance then re-run to resume."
                )
            if status_code not in (0, None):
                raise ValueError(
                    f"MiniMax API error (base_resp.status_code={status_code}): "
                    f"{status_msg}"
                )

        # Newer envelope style
        error = data.get("error", {})
        if isinstance(error, dict):
            msg = str(error.get("message", "")).lower()
            if any(phrase in msg for phrase in _CREDIT_ERROR_PHRASES):
                raise CreditExhaustedException(
                    f"HTTP 200 but error field signals credit error: "
                    f"'{error.get('message', '')}'. "
                    f"Top up your balance then re-run to resume."
                )

    def _backoff(self, attempt: int, extra_jitter: float = 1.0) -> float:
        """Exponential backoff capped at max_backoff, with random jitter."""
        base   = self.initial_backoff * (2 ** attempt)
        jitter = random.uniform(0, extra_jitter)
        return min(base + jitter, self.max_backoff)

    @staticmethod
    def _parse_response(data: dict) -> CompletionResult:
        """Extract text content and usage from the API response dict."""
        choices = data.get("choices", [])
        if not choices:
            raise ValueError(f"API returned no choices. Full response: {data}")

        message = choices[0].get("message", {})
        content = message.get("content", "").strip()
        if not content:
            content = message.get("reasoning_content", "").strip()
        if not content:
            raise ValueError(f"API returned empty content. Full response: {data}")

        usage = data.get("usage", {})
        p_tok = usage.get("prompt_tokens",     0)
        c_tok = usage.get("completion_tokens", 0)

        logger.debug(
            "Tokens used - prompt: %d  completion: %d  total: %d",
            p_tok, c_tok, p_tok + c_tok,
        )

        return CompletionResult(
            content           = content,
            prompt_tokens     = p_tok,
            completion_tokens = c_tok,
            total_tokens      = p_tok + c_tok,
        )
