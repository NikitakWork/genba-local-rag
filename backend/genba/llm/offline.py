"""Deterministic offline LLM adapter for testing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

from genba.llm_adapter import (
    BaseLLMAdapter,
    Completion,
    CompletionChunk,
    Message,
)

logger = logging.getLogger(__name__)


class DeterministicOfflineAdapter(BaseLLMAdapter):
    """Offline adapter that returns predefined responses from fixtures."""

    def __init__(self, model: str = "offline", fixtures_path: str = "./tests/fixtures/llm_responses"):
        super().__init__(model)
        self.fixtures_path = Path(fixtures_path)
        self._fixtures: Dict[str, Any] = {}
        self._load_fixtures()

    def _load_fixtures(self) -> None:
        """Load fixture responses from JSON files."""
        if not self.fixtures_path.exists():
            logger.warning(f"Fixtures path not found: {self.fixtures_path}")
            return

        for fixture_file in self.fixtures_path.glob("*.json"):
            try:
                with fixture_file.open("r", encoding="utf-8") as f:
                    self._fixtures[fixture_file.stem] = json.load(f)
            except Exception as e:
                logger.error(f"Failed to load fixture {fixture_file}: {e}")

    def complete(self, messages: list[Message], **kwargs) -> Completion:
        """Return deterministic response based on last user message."""
        # Extract question from messages
        question = ""
        for msg in reversed(messages):
            if msg.role == "user":
                question = msg.content
                break

        # Try to find matching fixture
        fixture_key = self._question_to_key(question)
        if fixture_key in self._fixtures:
            fixture = self._fixtures[fixture_key]
            return Completion(
                content=fixture.get("answer", "No answer in fixture"),
                model=self.model,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                metadata={"fixture": fixture_key, "offline": True},
                citations=fixture.get("citations", []),
            )

        # Default fallback response
        return Completion(
            content="[OFFLINE MODE] No fixture matched for this question. "
            "Add a fixture file in tests/fixtures/llm_responses/ with the question as key.",
            model=self.model,
            usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            metadata={"offline": True, "matched": False},
            citations=[],
        )

    def stream(self, messages: list[Message], **kwargs):
        """Stream the completion (yields all at once for offline)."""
        completion = self.complete(messages, **kwargs)
        yield CompletionChunk(content=completion.content, is_final=True)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return dummy embeddings (deterministic hash-based)."""
        import hashlib
        embeddings = []
        for text in texts:
            # Create deterministic "embedding" from hash
            h = hashlib.md5(text.encode()).hexdigest()
            # Convert to 768-dim vector
            vec = [float(int(h[i:i+2], 16)) / 255.0 for i in range(0, min(len(h), 32), 2)]
            # Pad or truncate to 768
            while len(vec) < 768:
                vec.extend(vec[:min(len(vec), 768 - len(vec))])
            embeddings.append(vec[:768])
        return embeddings

    def structured_complete(
        self, messages: list[Message], response_model: type, **kwargs
    ) -> Any:
        """Return default instance of response model."""
        completion = self.complete(messages, **kwargs)
        try:
            data = json.loads(completion.content)
            return response_model(**data)
        except Exception:
            return response_model()

    def _question_to_key(self, question: str) -> str:
        """Convert question to fixture key."""
        import hashlib
        # Use first 50 chars of hash as key
        h = hashlib.md5(question.strip().lower().encode()).hexdigest()
        return f"q_{h[:20]}"
