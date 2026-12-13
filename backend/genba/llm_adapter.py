"""LLM adapter for GENBA with evidence-grounded generation and Japanese support."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Protocol, TypeVar

from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

from genba.config import get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass
class Message:
    """Chat message."""

    role: str  # system, user, assistant
    content: str


@dataclass
class Completion:
    """LLM completion response."""

    content: str
    model: str
    usage: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    citations: list = field(default_factory=list)  # Evidence citations


@dataclass
class CompletionChunk:
    """Streaming completion chunk."""

    content: str
    is_final: bool = False
    citations: list = field(default_factory=list)


class LLMAdapter(Protocol):
    """Protocol for LLM adapters."""

    def complete(self, messages: list[Message], **kwargs) -> Completion: ...
    def stream(
        self, messages: list[Message], **kwargs
    ) -> Iterator[CompletionChunk]: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...
    def count_tokens(self, text: str) -> int: ...
    def structured_complete(
        self, messages: list[Message], response_model: type[T], **kwargs
    ) -> T: ...


class BaseLLMAdapter(ABC):
    """Base class for LLM adapters."""

    def __init__(self, model: str, **kwargs):
        self.model = model
        self.settings = get_settings()
        if self.settings.openai_base_url or self.settings.openai_api_key:
            base_url = self.settings.openai_base_url or "https://api.openai.com/v1"
            api_key = self.settings.openai_api_key or "ollama"
        else:
            base_url = f"{self.settings.ollama_base_url}/v1"
            api_key = "ollama"
        self.client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
        )
        self.sync_client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )

    @abstractmethod
    def complete(self, messages: list[Message], **kwargs) -> Completion:
        pass

    @abstractmethod
    def stream(self, messages: list[Message], **kwargs) -> Iterator[CompletionChunk]:
        pass

    @abstractmethod
    def embed(self, texts: list[str]) -> list[list[float]]:
        pass

    def count_tokens(self, text: str) -> int:
        """Rough token count estimation."""
        return len(text) // 4

    def structured_complete(
        self, messages: list[Message], response_model: type[T], **kwargs
    ) -> T:
        """Default implementation."""
        raise NotImplementedError("Structured completion not implemented")


class OllamaAdapter(BaseLLMAdapter):
    """Ollama LLM adapter with Japanese support and evidence grounding."""

    def _prepare_request(self, messages: list[Message], **kwargs) -> dict:
        """Prepare request parameters."""
        settings = get_settings()
        keep_alive = kwargs.pop("keep_alive", settings.keep_alive)
        request = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", settings.temperature),
            "seed": kwargs.get("seed", settings.seed),
            **kwargs,
        }
        # Ollama expects keep_alive in extra_body
        if keep_alive is not None:
            request.setdefault("extra_body", {})["keep_alive"] = keep_alive
        return request

    def complete(self, messages: list[Message], **kwargs) -> Completion:
        """Generate completion with evidence grounding."""
        request = self._prepare_request(messages, **kwargs)

        start_time = __import__("time").time()
        response = self.sync_client.chat.completions.create(**request)
        elapsed = __import__("time").time() - start_time

        choice = response.choices[0]
        assistant_content = choice.message.content or ""

        # Extract citations if present in the response
        citations = self._extract_citations(assistant_content)

        return Completion(
            content=assistant_content,
            model=self.model,
            usage={
                "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
                "completion_tokens": response.usage.completion_tokens
                if response.usage
                else 0,
                "total_tokens": response.usage.total_tokens if response.usage else 0,
            },
            metadata={
                "elapsed_seconds": elapsed,
                "finish_reason": choice.finish_reason,
            },
            citations=citations,
        )

    def _extract_citations(self, text: str) -> list:
        """Extract document citations from response text.

        Looks for patterns like [1], [2] or (Source: ...) patterns.
        """
        citations = []
        # Look for [N] pattern citations
        import re

        matches = re.findall(r"\[(\d+)\]", text)
        for match in matches:
            citations.append({"source_idx": int(match), "text": f"[{match}]"})
        return citations

    def stream(self, messages: list[Message], **kwargs) -> Iterator[CompletionChunk]:
        """Stream completion."""
        request = self._prepare_request(messages, **kwargs)
        request["stream"] = True

        response = self.sync_client.chat.completions.create(**request)

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield CompletionChunk(
                    content=chunk.choices[0].delta.content,
                    is_final=chunk.choices[0].finish_reason is not None,
                )

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings."""
        settings = get_settings()
        response = self.sync_client.embeddings.create(
            model=settings.embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def structured_complete(
        self, messages: list[Message], response_model: type[T], **kwargs
    ) -> T:
        """Structured completion using JSON mode."""
        request = self._prepare_request(messages, **kwargs)
        request["response_format"] = {"type": "json_object"}

        try:
            # Use complete with the modified request
            completion = self.sync_client.chat.completions.create(**request)
            content = completion.choices[0].message.content or "{}"
            data = json.loads(content)
            return response_model(**data)
        except Exception as e:
            logger.warning(f"Structured completion failed: {e}, returning default")
            return response_model()

    def _extract_evidence(self, retrieval_results: list) -> list:
        """Extract evidence citations from retrieval results.

        Converts retrieval chunks into citation format for LLM prompting.
        """
        citations = []
        for i, result in enumerate(retrieval_results, 1):
            doc = result.document if hasattr(result, "document") else None
            doc_info = doc.doc_id[:8] if doc else "unknown"
            page = getattr(result, "page", 0)
            chunk_idx = getattr(result, "chunk_index", 0)

            citations.append(
                {
                    "source": f"Doc {doc_info}, Page {page}, Chunk {chunk_idx}",
                    "content": result.chunk.content[:200]
                    if hasattr(result, "chunk")
                    else "",
                    "rank": i,
                }
            )
        return citations


class EvidenceGroundedPrompt:
    """Helper class for building evidence-grounded prompts."""

    @staticmethod
    def _detect_language(question: str, language: str = "mixed") -> str:
        """Resolve response language from explicit flag or question script."""
        lang = (language or "mixed").lower()
        if lang.startswith("ru"):
            return "ru"
        if lang.startswith("ja"):
            return "ja"
        if lang.startswith("en"):
            return "en"
        # Auto-detect from question text when language == "mixed"
        if any("\u0400" <= ch <= "\u04ff" for ch in question):
            return "ru"
        if any(
            "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff"
            for ch in question
        ):
            return "ja"
        return "en"

    @staticmethod
    def build_answer_prompt(
        question: str, retrieval_results: list, language: str = "ja"
    ) -> str:
        """Build a prompt for evidence-grounded answer generation.

        The prompt instructs the LLM to:
        1. Answer based ONLY on the provided sources
        2. Cite specific sources for each factual claim
        3. If insufficient evidence, abstain from answering
        4. Respond in the same language as the question
        """
        resolved_lang = EvidenceGroundedPrompt._detect_language(question, language)

        if resolved_lang == "ja":
            language_instruction = "（日本語で回答してください）"
            answer_language = "Japanese"
        elif resolved_lang == "ru":
            language_instruction = "(Ответь строго на русском языке)"
            answer_language = "Russian"
        else:
            language_instruction = "(Answer in English)"
            answer_language = "English"

        # Build sources section
        sources_section = "\n\n---\n\n".join(
            [
                f"Source [{i + 1}]: {getattr(cite, 'source', '') or getattr(cite, 'document_id', 'unknown')} "
                f"(page {getattr(cite, 'page', 0)}, chunk {getattr(cite, 'chunk_index', 0)})\n"
                f"{cite.content}"
                for i, cite in enumerate(retrieval_results)
            ]
        )

        prompt = f"""# Evidence-Grounded Answer Generation

Question: {question}
{language_instruction}

Available technical sources:
{sources_section}

## Strict Rules

1. **Evidence only**: Answer using ONLY facts explicitly stated in the sources above. Do NOT use external knowledge, assumptions, or guesswork.
2. **Explicit citations**: Cite sources inline for every factual claim using `[1]`, `[2]`, etc.
3. **Abstain when insufficient**: If the provided sources do not contain enough evidence to answer the question, reply clearly that there is insufficient evidence in the available documentation and do NOT fabricate details.
4. **Language**: Respond in {answer_language}.
5. **Concise & structured**: Be concise, accurate, and directly answer the question.

## Answer {language_instruction}:
"""
        return prompt

    @staticmethod
    def build_abstention_message(language: str = "ja", question: str = "") -> str:
        """Build a message when insufficient evidence is found."""
        resolved_lang = EvidenceGroundedPrompt._detect_language(question, language)
        if resolved_lang == "ja":
            return "「利用可能な技術文書から、この質問に対する十分な根拠を確認できませんでした。」"
        if resolved_lang == "ru":
            return "В доступной технической документации недостаточно данных для ответа на этот вопрос (или у текущей роли нет доступа к соответствующим документам)."
        return "No sufficient evidence found in available documentation."


def get_default_llm() -> BaseLLMAdapter:
    """Get default LLM adapter based on settings."""
    from genba.config import get_settings

    settings = get_settings()
    if settings.offline_mode:
        from genba.llm.offline import DeterministicOfflineAdapter

        return DeterministicOfflineAdapter(
            model="offline",
            fixtures_path=settings.fixtures_path,
        )
    return OllamaAdapter(model=settings.default_model)
