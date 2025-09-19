# app/llm.py
from __future__ import annotations

import os
import time
import random
import logging
from typing import List, Dict, Any, Optional, Callable

from openai import OpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError, APIError, BadRequestError

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("llm")
if not logger.handlers:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

# ---- Env knobs ----
DEFAULT_CHAT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")          # for paper generation
EMBED_MODEL        = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large")

# Embedding batching knobs (to avoid 300k tokens / request limit)
EMBED_BATCH_TOKENS_MAX = int(os.getenv("EMBED_BATCH_TOKENS_MAX", "230000"))  # token budget per request
EMBED_BATCH_SIZE_MAX   = int(os.getenv("EMBED_BATCH_SIZE_MAX", "128"))       # safety cap on items per batch
# Rough token estimate (len/4 is usually fine for English)
def _est_tokens(s: str) -> int:
    return max(1, len(s) // 4)

OPENAI_REQUEST_TIMEOUT = float(os.getenv("OPENAI_REQUEST_TIMEOUT", "120"))  # seconds
OPENAI_MAX_RETRIES     = int(os.getenv("OPENAI_MAX_RETRIES", "3"))
OPENAI_BACKOFF_BASE    = float(os.getenv("OPENAI_BACKOFF_BASE", "0.6"))     # seconds

# Single client with request timeout
client = OpenAI(timeout=OPENAI_REQUEST_TIMEOUT)


def _with_retries(fn: Callable[[], Any], what: str):
    """
    Generic retry wrapper for OpenAI SDK calls with exponential backoff + jitter.
    Raises the last exception if all retries fail.
    """
    for attempt in range(1, OPENAI_MAX_RETRIES + 1):
        try:
            return fn()
        except (APIConnectionError, APITimeoutError) as e:
            if attempt < OPENAI_MAX_RETRIES:
                delay = OPENAI_BACKOFF_BASE * (2 ** (attempt - 1)) * (1 + random.random() * 0.25)
                logger.warning("%s failed (%s). Retrying in %.2fs (%d/%d)...", what, type(e).__name__, delay, attempt, OPENAI_MAX_RETRIES)
                time.sleep(delay)
                continue
            logger.error("%s failed after retries: %s", what, repr(e))
            raise
        except RateLimitError as e:
            if attempt < OPENAI_MAX_RETRIES:
                delay = OPENAI_BACKOFF_BASE * (2 ** attempt)
                logger.warning("%s rate limited. Retrying in %.2fs (%d/%d)...", what, delay, attempt, OPENAI_MAX_RETRIES)
                time.sleep(delay)
                continue
            logger.error("%s rate limit after retries: %s", what, repr(e))
            raise
        except APIError as e:
            # Retry 5xx once/twice
            if 500 <= (getattr(e, "status_code", 500)) < 600 and attempt < OPENAI_MAX_RETRIES:
                delay = OPENAI_BACKOFF_BASE * (2 ** (attempt - 1))
                logger.warning("%s server error %s. Retrying in %.2fs (%d/%d)...", what, getattr(e, "status_code", "5xx"), delay, attempt, OPENAI_MAX_RETRIES)
                time.sleep(delay)
                continue
            logger.error("%s APIError: %s", what, repr(e))
            raise
        except BadRequestError as e:
            # For embeddings: token overrun etc. -> don't retry same payload
            logger.error("%s APIError: %s", what, repr(e))
            raise
        except Exception as e:
            logger.error("%s unexpected error: %s", what, repr(e))
            raise


def embed_texts(texts: List[str], dimensions: Optional[int] = None) -> List[List[float]]:
    """
    Embed a list of strings with safe batching by token budget and item count.
    Returns a list of embedding vectors in the same order as `texts`.
    """
    if not texts:
        return []

    out: List[List[float]] = []
    batch: List[str] = []
    tok_count = 0

    def _flush():
        nonlocal out, batch, tok_count
        if not batch:
            return
        b = list(batch)
        batch = []
        tok_count = 0

        def _call():
            return client.embeddings.create(model=EMBED_MODEL, input=b, dimensions=dimensions)

        resp = _with_retries(_call, "embeddings.create")
        out.extend([d.embedding for d in resp.data])

    for t in texts:
        t = t or ""
        t_tok = _est_tokens(t)
        # If adding this text would exceed budget or batch size, flush first
        if batch and (tok_count + t_tok > EMBED_BATCH_TOKENS_MAX or len(batch) >= EMBED_BATCH_SIZE_MAX):
            _flush()
        batch.append(t)
        tok_count += t_tok

    _flush()
    return out


def chat(
    messages: List[Dict[str, str]],
    system: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    """
    Paper composition via Chat Completions.
    """
    from openai.types.chat import ChatCompletionMessageParam

    if system:
        messages = [{"role": "system", "content": system}] + messages

    # Convert to typed params
    typed: List[ChatCompletionMessageParam] = []
    for m in messages:
        typed.append({"role": m["role"], "content": m["content"]})

    def _call():
        return client.chat.completions.create(
            model=model or DEFAULT_CHAT_MODEL,
            messages=typed,
            temperature=0.2,
        )

    resp = _with_retries(_call, "chat.completions.create")
    return resp.choices[0].message.content or ""
