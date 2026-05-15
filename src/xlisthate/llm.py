from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import httpx


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMRequest:
    system: str
    user: str
    model: str
    temperature: float = 0.0


class LLMClient:
    def generate_binary(self, req: LLMRequest) -> int:
        raw = self.generate_text(req).strip()
        if raw in {"0", "1"}:
            return int(raw)
        lower = raw.lower()
        m = re.search(r"<a>\s*(yes|no)\s*</a>", lower)
        if m:
            return 1 if m.group(1) == "yes" else 0
        if "yes" in lower and "no" not in lower:
            return 1
        if "no" in lower and "yes" not in lower:
            return 0
        compact = raw.replace(" ", "")
        if compact.startswith("0"):
            return 0
        if compact.startswith("1"):
            return 1
        raise LLMError(f"Could not parse binary response: {raw!r}")

    def generate_text(self, req: LLMRequest) -> str:
        raise NotImplementedError


class OllamaClient(LLMClient):
    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate_text(self, req: LLMRequest) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": req.model,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": req.user},
            ],
            "options": {"temperature": req.temperature},
            "stream": False,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["message"]["content"]


class OpenRouterClient(LLMClient):
    def __init__(self, api_key: str, timeout: float = 120.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    def generate_text(self, req: LLMRequest) -> str:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": req.model,
            "messages": [
                {"role": "system", "content": req.system},
                {"role": "user", "content": req.user},
            ],
            "temperature": req.temperature,
        }
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]


class JsonCache:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, int] = {}
        if self.path.exists():
            self.data = json.loads(self.path.read_text())

    @staticmethod
    def key(*parts: str) -> str:
        joined = "||".join(parts)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()

    def get(self, k: str) -> int | None:
        return self.data.get(k)

    def set(self, k: str, value: int) -> None:
        self.data[k] = int(value)

    def flush(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2, sort_keys=True))
