"""Token counting via Anthropic's count_tokens API (no byte spans)."""

import time

import anthropic

from systems.tokenization.claude_tokenizer import helpers


class ClaudeTokenCounter:
    """Counts tokens for one model, retrying rate-limit, server and connection errors."""

    def __init__(self, model: str, rate_limiter: helpers.RateLimiter, api_key: str | None = None, max_retries: int = 5) -> None:
        self.model = model
        self.rate_limiter = rate_limiter
        self.client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.max_retries = max_retries

    def count(self, text: str) -> int:
        last_exc = None
        for attempt in range(self.max_retries):
            self.rate_limiter.acquire()
            try:
                resp = self.client.messages.count_tokens(
                    model=self.model,
                    messages=[{"role": "user", "content": text}],
                )
                return resp.input_tokens
            except anthropic.APIStatusError as e:
                last_exc = e
                if e.status_code == 429 or e.status_code >= 500:
                    time.sleep(min(2**attempt, 30))
                    continue
                raise
            except anthropic.APIConnectionError as e:
                last_exc = e
                time.sleep(min(2**attempt, 30))
                continue
        raise RuntimeError(
            f"count_tokens failed after {self.max_retries} attempts for model {self.model!r}"
        ) from last_exc
