"""Tokens spent per LLM provider: logged per run, and kept in a small JSON file so the launcher can tell whether
a Scout top-up would eat the tokens the next Maker run needs.

Dec 7: Groq's free 200,000 tokens a day were used up and Gemini was down, so the 09:00 and 14:00 runs made
nothing - and a Scout top-up had spent part of those tokens before the 14:00 Maker run started.

The file (``data/llm-usage.json``, ``LLM_USAGE_FILE`` overrides it) is shared by the Maker and the Scout (the
Scout's venv imports this module), because both spend from the same Groq key. It holds, per provider, the
(time, tokens) of each call in the last 24 hours - Groq's daily limit is a rolling window ("try again in 26m") -
and the total tokens of the last Maker runs, which sizes what the next run needs. Accounting is best-effort:
a broken or unreadable file never fails a run (it is rewritten), and nothing here makes a network call."""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import time
from pathlib import Path

log = logging.getLogger("purffle.usage")

WINDOW_SECONDS = 24 * 3600
MAX_RUNS = 10
# Free daily token limits we budget against. Groq: 200,000 a day on the free tier (the 429 body reports the real
# figure, and that replaces this one). Providers not listed have no daily token figure to budget against.
DAILY_LIMITS = {"groq": 200_000}
# What one Maker run needs when no run has been recorded yet (a Dec 7 run spends roughly this on a script,
# its fact check and the title candidates), and what a Scout top-up costs.
DEFAULT_RUN_TOKENS = 60_000
DEFAULT_TOPUP_TOKENS = 25_000
MIN_RUN_TOKENS, MAX_RUN_TOKENS = 30_000, 150_000
RUN_HEADROOM = 1.25                    # the next run may be a little bigger than the biggest of the last ones

# "Limit 200000, Used 199342, Requested 4359" in Groq's tokens-per-day 429.
_TPD_RE = re.compile(r"(?i)per day \(TPD\).{0,40}?Limit\s+(\d+),\s*Used\s+(\d+)")


def usage_path(data_dir: str | os.PathLike | None = None) -> Path:
    env = os.getenv("LLM_USAGE_FILE")
    if env:
        return Path(env)
    return Path(data_dir or "data") / "llm-usage.json"


def parse_daily_limit(error_text: str) -> tuple[int, int] | None:
    """(limit, used) from a tokens-per-day 429 message, or None for any other error."""
    m = _TPD_RE.search(str(error_text))
    return (int(m.group(1)), int(m.group(2))) if m else None


class UsageLedger:
    """Tokens spent today by provider. ``run`` holds this run's spending, for the end-of-run log line."""

    def __init__(self, path: str | os.PathLike, source: str = "maker", now=time.time):
        self.path, self.source, self._now = Path(path), source, now
        # provider -> [calls, prompt tokens, completion tokens] for this run
        self.run: dict[str, list[int]] = {}

    # -- file -----------------------------------------------------------------------------------------------
    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("events", {})
                data.setdefault("limits", {})
                data.setdefault("runs", [])
                return data
        except (OSError, ValueError):
            pass
        return {"events": {}, "limits": {}, "runs": []}

    def _save(self, data: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".llm-usage-", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, self.path)
        except OSError as e:                                   # accounting never fails a run
            log.debug("could not write %s: %s", self.path, e)

    def _prune(self, data: dict) -> None:
        cutoff = self._now() - WINDOW_SECONDS
        for name in list(data["events"]):
            data["events"][name] = [e for e in data["events"][name] if e[0] >= cutoff]
            if not data["events"][name]:
                del data["events"][name]

    # -- recording --------------------------------------------------------------------------------------------
    def record(self, provider: str, prompt: int, completion: int) -> None:
        """One answered call. ``prompt`` / ``completion`` are the provider's own usage counts."""
        prompt, completion = max(0, int(prompt or 0)), max(0, int(completion or 0))
        r = self.run.setdefault(provider, [0, 0, 0])
        r[0] += 1
        r[1] += prompt
        r[2] += completion
        data = self._load()
        self._prune(data)
        data["events"].setdefault(provider, []).append([round(self._now(), 1), prompt + completion])
        self._save(data)

    def note_daily_limit(self, provider: str, error_text: str) -> None:
        """A tokens-per-day 429 states the real limit and what was used: believe it (other callers of the same
        key - the Scout, a test render - spend from it too)."""
        found = parse_daily_limit(error_text)
        if not found:
            return
        limit, used = found
        data = self._load()
        self._prune(data)
        counted = sum(e[1] for e in data["events"].get(provider, []))
        data["limits"][provider] = limit
        if used > counted:                                     # tokens we did not see: account for them now
            data["events"].setdefault(provider, []).append([round(self._now(), 1), used - counted])
        self._save(data)

    def finish_run(self) -> None:
        """Remember this run's total tokens (all providers), so the next run's need can be sized from it."""
        total = sum(r[1] + r[2] for r in self.run.values())
        if not total or self.source != "maker":
            return
        data = self._load()
        self._prune(data)
        data["runs"] = (data["runs"] + [[round(self._now(), 1), total]])[-MAX_RUNS:]
        self._save(data)

    # -- reading ----------------------------------------------------------------------------------------------
    def used(self, provider: str) -> int:
        data = self._load()
        self._prune(data)
        return sum(e[1] for e in data["events"].get(provider, []))

    def limit(self, provider: str) -> int | None:
        return self._load()["limits"].get(provider) or DAILY_LIMITS.get(provider)

    def remaining(self, provider: str) -> int | None:
        """Tokens left in the last-24-hours window, or None for a provider with no daily token figure."""
        lim = self.limit(provider)
        return None if not lim else max(0, int(lim) - self.used(provider))

    def run_need(self) -> int:
        """Tokens one Maker run needs: a little over the biggest of the last few runs, within sane bounds."""
        runs = [r[1] for r in self._load()["runs"][-5:] if len(r) > 1]
        if not runs:
            return DEFAULT_RUN_TOKENS
        return int(min(MAX_RUN_TOKENS, max(MIN_RUN_TOKENS, max(runs) * RUN_HEADROOM)))

    def summary(self) -> str:
        if not self.run:
            return "LLM tokens this run: none"
        parts, total = [], 0
        for name in sorted(self.run):
            calls, p, c = self.run[name]
            total += p + c
            rem = self.remaining(name)
            parts.append(f"{name} {p + c:,} ({calls} call{'s' * (calls != 1)}, in {p:,} / out {c:,})"
                         + (f", about {rem:,} left in its 24h window" if rem is not None else ""))
        return f"LLM tokens this run: {total:,} - " + "; ".join(parts)


def topup_guard(ledger: UsageLedger, *, run_need: int | None = None, topup_need: int = DEFAULT_TOPUP_TOKENS,
                provider: str = "groq") -> tuple[bool, str]:
    """May a Scout top-up spend ``provider`` tokens now? The Maker run has priority: a top-up goes ahead only if
    the tokens left cover that run AND the top-up. Returns (allowed, one-line reason). Unknown -> allowed."""
    rem = ledger.remaining(provider)
    need = ledger.run_need() if run_need is None else run_need
    if rem is None:
        return True, f"no daily token figure for {provider}"
    if rem < need + topup_need:
        return False, (f"{provider} has about {rem:,} tokens left; a Maker run needs about {need:,} and a "
                       f"top-up about {topup_need:,} - keeping them for the Maker run")
    return True, f"{provider} has about {rem:,} tokens left (Maker run {need:,} + top-up {topup_need:,})"
