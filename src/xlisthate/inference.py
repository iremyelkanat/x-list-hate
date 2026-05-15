from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from rich.console import Console
from rich.progress import track

from xlisthate.llm import JsonCache, LLMClient, LLMError, LLMRequest
from xlisthate.prompts import CHECKLIST_QUESTIONS, build_system_prompt, build_user_prompt


@dataclass
class ChecklistInferencer:
    client: LLMClient
    model: str
    cache: JsonCache
    console: Console | None = None
    max_retries: int = 3

    def run(self, frame: pd.DataFrame, dataset_name: str = "dataset", show_progress: bool = True) -> pd.DataFrame:
        out = frame.copy()
        for q in CHECKLIST_QUESTIONS:
            values: list[int] = []
            cache_hits = 0
            records = list(out.to_dict(orient="records"))
            iterator = track(
                records,
                description=f"[cyan]{dataset_name}[/cyan] {q.key} ({q.title})",
                disable=not show_progress,
            )
            for row in iterator:
                text = row["text"]
                cache_key = self.cache.key(self.model, q.key, text)
                cached = self.cache.get(cache_key)
                if cached is not None:
                    cache_hits += 1
                    values.append(cached)
                    continue

                req = LLMRequest(
                    system=build_system_prompt(q),
                    user=build_user_prompt(text=text, criterion=q),
                    model=self.model,
                    temperature=0.0,
                )
                val = self._generate_with_retries(req)
                self.cache.set(cache_key, val)
                values.append(val)

            out[q.key] = values
            self.cache.flush()
            if self.console and show_progress:
                total = len(records)
                misses = total - cache_hits
                self.console.print(
                    f"[dim]{dataset_name} {q.key}: cache_hits={cache_hits} misses={misses} total={total}[/dim]"
                )

        return out

    def _generate_with_retries(self, req: LLMRequest) -> int:
        current_req = req
        for attempt in range(1, self.max_retries + 1):
            try:
                return self.client.generate_binary(current_req)
            except LLMError:
                if attempt == self.max_retries:
                    break
                current_req = LLMRequest(
                    system=current_req.system,
                    user=(
                        current_req.user
                        + "\n\nIMPORTANT: Output must end with exactly one tag: <a>Yes</a> or <a>No</a>. "
                          "Do not output any other final answer format."
                    ),
                    model=current_req.model,
                    temperature=current_req.temperature,
                )

        # Last-resort normalization pass: ask model to convert its own output style into required tag.
        raw = self.client.generate_text(req)
        normalize_req = LLMRequest(
            system="You are a strict formatter. Return only <a>Yes</a> or <a>No</a>.",
            user=(
                "Normalize this answer into one of the two allowed outputs.\n"
                f"Answer to normalize:\n{raw}\n\n"
                "Return exactly one: <a>Yes</a> or <a>No</a>."
            ),
            model=req.model,
            temperature=0.0,
        )
        return self.client.generate_binary(normalize_req)
