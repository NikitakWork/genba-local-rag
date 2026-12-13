"""Japanese tokenization for GENBA with sudachipy and regex fallback."""

from __future__ import annotations

import importlib.util
import re
from typing import List

# Fallback patterns for Japanese tokenization (used when sudachipy unavailable)
# Matches Japanese characters (Hiragana, Katakana, Kanji) and technical terms
_JP_PATTERN = re.compile(r"[一-龯ぁ-んァ-ン]+")
_TECH_PATTERN = re.compile(r"[a-zA-Z0-9_.-]+")

_HAS_SUDACHI = importlib.util.find_spec("sudachipy") is not None


class JapaneseTokenizer:
    """Japanese tokenizer supporting sudachipy with regex fallback."""

    def __init__(self, use_sudachipy: bool = True):
        self.use_sudachipy = use_sudachipy and _HAS_SUDACHI
        self._tokenizer = None
        self._dictionary = None

        if self.use_sudachipy:
            try:
                import sudachipy

                self._dictionary = sudachipy.Dictionary()
                self._tokenizer = self._dictionary.tokenizer()
            except Exception:
                self.use_sudachipy = False
                self._tokenizer = None
                self._dictionary = None

    def tokenize(self, text: str) -> List[str]:
        """Tokenize Japanese text, returning list of surface forms."""
        if not text:
            return []

        if self.use_sudachipy and self._tokenizer is not None:
            # Use sudachipy for proper morphological analysis
            tokens = self._tokenizer.tokenize(text)
            surfaces = [token.surface() for token in tokens]
            # Filter out whitespace and single-char particles where possible
            return [s for s in surfaces if s.strip()]
        else:
            # Fallback: extract Japanese characters and technical terms
            tokens = []

            # Extract Japanese character sequences
            japanese_parts = _JP_PATTERN.findall(text)
            for part in japanese_parts:
                # Split into individual characters or meaningful chunks
                for ch in part:
                    if ch.strip():
                        tokens.append(ch)

            # Extract alphanumeric technical terms
            tech_parts = _TECH_PATTERN.findall(text)
            for part in tech_parts:
                if part.strip() and len(part) >= 2:
                    tokens.append(part)

            return tokens

    def tokenize_with_pos(self, text: str) -> List[dict]:
        """Tokenize with part-of-speech information (sudachipy) or basic tags (fallback)."""
        if not text:
            return []

        if self.use_sudachipy and self._tokenizer is not None:
            tokens = self._tokenizer.tokenize(text)
            result = []
            for token in tokens:
                morpheme = token
                pos_info = morpheme.part_of_speech()
                result.append(
                    {
                        "surface": morpheme.surface(),
                        "pos": pos_info[0] if pos_info else "unknown",
                        "dictionary_form": morpheme.dictionary_form(),
                        "reading_form": morpheme.reading_form(),
                        "is_oov": morpheme.is_oov(),
                    }
                )
            return result
        else:
            # Basic POS fallback: mark Japanese chars as NOUN, alphanumeric as TECH
            result = []
            japanese_parts = _JP_PATTERN.findall(text)
            tech_parts = _TECH_PATTERN.findall(text)

            for part in japanese_parts:
                for ch in part:
                    result.append(
                        {
                            "surface": ch,
                            "pos": "NOUN",
                            "dictionary_form": ch,
                            "reading_form": ch,
                            "is_oov": False,
                        }
                    )

            for part in tech_parts:
                result.append(
                    {
                        "surface": part,
                        "pos": "TECH",
                        "dictionary_form": part,
                        "reading_form": part,
                        "is_oov": False,
                    }
                )

            return result

    def normalize_text(self, text: str) -> str:
        """Normalize Japanese text: lowercase alphanumeric, normalize whitespace."""
        if not text:
            return text

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Normalize commonly occurring patterns
        # This is a basic normalization; sudachipy handles more sophisticated normalization
        text = re.sub(r"[ー]", "", text)  # Remove long sound marks

        return text


# Create a default instance for convenience
_default_tokenizer: JapaneseTokenizer = JapaneseTokenizer(use_sudachipy=True)


def get_tokenizer() -> JapaneseTokenizer:
    """Get the default Japanese tokenizer instance."""
    return _default_tokenizer


def tokenize(text: str) -> List[str]:
    """Convenience function to tokenize Japanese text."""
    return _default_tokenizer.tokenize(text)


def tokenize_with_pos(text: str) -> List[dict]:
    """Convenience function to tokenize with POS tags."""
    return _default_tokenizer.tokenize_with_pos(text)
