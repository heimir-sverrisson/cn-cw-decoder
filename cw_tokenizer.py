"""56-class CTC Morse character tokenizer, streaming decoder, and CER/WER."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from morse_generator import MORSE_CODE_TABLE

BLANK_ID: Final[int] = 0
SPACE_ID: Final[int] = 1
BLANK_SYMBOL: Final[str] = "<blank>"
SPACE_SYMBOL: Final[str] = " "

MORSE_SYMBOLS: Final[tuple[str, ...]] = tuple(MORSE_CODE_TABLE.keys())
VOCAB_TOKENS: Final[tuple[str, ...]] = (
    BLANK_SYMBOL,
    SPACE_SYMBOL,
    *MORSE_SYMBOLS,
)
VOCAB_SIZE: Final[int] = len(VOCAB_TOKENS)


@dataclass(frozen=True)
class ErrorStats:
    """Corpus-level character and word edit distance accumulators."""

    char_edits: int
    ref_chars: int
    word_edits: int
    ref_words: int

    @property
    def cer(self) -> float:
        """Micro-averaged Character Error Rate across accumulated samples."""
        if self.ref_chars == 0:
            return 0.0 if self.char_edits == 0 else 1.0
        return float(self.char_edits) / float(self.ref_chars)

    @property
    def wer(self) -> float:
        """Micro-averaged Word Error Rate across accumulated samples."""
        if self.ref_words == 0:
            return 0.0 if self.word_edits == 0 else 1.0
        return float(self.word_edits) / float(self.ref_words)


class CwTokenizer:
    """Bijective character tokenizer for 56-class CW CTC sequence models."""

    def __init__(self) -> None:
        self._id_to_token: tuple[str, ...] = VOCAB_TOKENS
        self._char_to_id: dict[str, int] = {
            SPACE_SYMBOL: SPACE_ID,
            **{ch: idx + 2 for idx, ch in enumerate(MORSE_SYMBOLS)},
        }

    @property
    def vocab_size(self) -> int:
        """Total number of CTC output classes including <blank> (56)."""
        return len(self._id_to_token)

    @property
    def blank_id(self) -> int:
        """CTC blank class index (0)."""
        return BLANK_ID

    @property
    def space_id(self) -> int:
        """Word-separator space class index (1)."""
        return SPACE_ID

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize text to single-space-separated encodable CW uppercase."""
        cleaned_words: list[str] = []
        for raw_word in text.split():
            kept = "".join(
                ch for ch in raw_word.upper() if ch in MORSE_CODE_TABLE
            )
            if kept:
                cleaned_words.append(kept)
        return " ".join(cleaned_words)

    def char_to_id(self, char: str) -> int:
        """Return integer token ID (1..55) for an encodable CW character."""
        if len(char) != 1:
            raise ValueError(f"Expected single character, got {char!r}")
        key = SPACE_SYMBOL if char == SPACE_SYMBOL else char.upper()
        if key not in self._char_to_id:
            raise ValueError(f"Unsupported CW character: {char!r}")
        return self._char_to_id[key]

    def id_to_char(self, token_id: int) -> str:
        """Return character for non-blank token ID (1..55), or '' for blank."""
        idx = int(token_id)
        if not (0 <= idx < len(self._id_to_token)):
            raise ValueError(
                f"token_id out of range [0, {len(self._id_to_token)}): {idx}"
            )
        if idx == BLANK_ID:
            return ""
        return self._id_to_token[idx]

    def encode(self, text: str) -> list[int]:
        """Normalize text and return list of non-blank CTC target IDs."""
        norm = self.normalize_text(text)
        return [self._char_to_id[ch] for ch in norm]

    def encode_array(self, text: str) -> NDArray[np.int32]:
        """Normalize text and return 1D int32 numpy array of target IDs."""
        return np.asarray(self.encode(text), dtype=np.int32)

    def decode_ids(self, token_ids: Sequence[int]) -> str:
        """Convert non-blank target IDs back into a character string."""
        return "".join(self.id_to_char(int(tid)) for tid in token_ids)

    def ctc_collapse(self, frame_ids: Sequence[int]) -> list[int]:
        """Collapse repeated frame IDs and remove CTC blank tokens."""
        collapsed: list[int] = []
        prev = -1
        for raw_id in frame_ids:
            tid = int(raw_id)
            if not (0 <= tid < len(self._id_to_token)):
                raise ValueError(
                    f"Frame token ID out of range [0, {self.vocab_size}): "
                    f"{tid}"
                )
            if tid != prev and tid != BLANK_ID:
                collapsed.append(tid)
            prev = tid
        return collapsed

    def decode_ctc_ids(
        self,
        frame_ids: Sequence[int],
        strip_spaces: bool = True,
    ) -> str:
        """Greedy-decode per-frame class IDs via CTC collapse rules."""
        text = self.decode_ids(self.ctc_collapse(frame_ids))
        if strip_spaces:
            return " ".join(text.split())
        return text

    def decode_ctc_logits(
        self,
        logits: NDArray[np.floating],
        strip_spaces: bool = True,
    ) -> str:
        """Greedy-decode (T, V) logits via argmax without runtime softmax."""
        if logits.ndim != 2 or logits.shape[1] != self.vocab_size:
            raise ValueError(
                f"Expected logits shape (T, {self.vocab_size}), "
                f"got {logits.shape}"
            )
        if logits.shape[0] == 0:
            return ""
        best_ids: list[int] = np.argmax(logits, axis=1).astype(int).tolist()
        return self.decode_ctc_ids(best_ids, strip_spaces=strip_spaces)


class StreamingCtcDecoder:
    """Hardware-style 1-register stateful greedy CTC frame decoder."""

    def __init__(self, tokenizer: CwTokenizer | None = None) -> None:
        self._tokenizer: CwTokenizer = (
            tokenizer if tokenizer is not None else CwTokenizer()
        )
        self._prev_id: int = -1
        self._emitted_chars: list[str] = []

    def reset(self) -> None:
        """Clear previous-token register and accumulated text buffer."""
        self._prev_id = -1
        self._emitted_chars = []

    def push_ids(self, frame_ids: Sequence[int]) -> str:
        """Consume a chunk of frame class IDs and return newly emitted text."""
        delta: list[str] = []
        vocab_n = self._tokenizer.vocab_size
        for raw_id in frame_ids:
            tid = int(raw_id)
            if not (0 <= tid < vocab_n):
                raise ValueError(
                    f"Frame token ID out of range [0, {vocab_n}): {tid}"
                )
            if tid != self._prev_id and tid != BLANK_ID:
                ch = self._tokenizer.id_to_char(tid)
                delta.append(ch)
                self._emitted_chars.append(ch)
            self._prev_id = tid
        return "".join(delta)

    def push_logits(self, logits: NDArray[np.floating]) -> str:
        """Consume a (T, V) chunk of logits via argmax and return new text."""
        vocab_n = self._tokenizer.vocab_size
        if logits.ndim != 2 or logits.shape[1] != vocab_n:
            raise ValueError(
                f"Expected logits shape (T, {vocab_n}), got {logits.shape}"
            )
        if logits.shape[0] == 0:
            return ""
        best_ids: list[int] = np.argmax(logits, axis=1).astype(int).tolist()
        return self.push_ids(best_ids)

    def transcript(self, strip_spaces: bool = True) -> str:
        """Return full decoded transcript accumulated since last reset()."""
        raw = "".join(self._emitted_chars)
        if strip_spaces:
            return " ".join(raw.split())
        return raw


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Compute Levenshtein edit distance in O(min(len(ref), len(hyp))) RAM."""
    if len(ref) < len(hyp):
        return edit_distance(hyp, ref)
    if len(hyp) == 0:
        return len(ref)

    prev_row = list(range(len(hyp) + 1))
    for r_item in ref:
        curr_row = [prev_row[0] + 1]
        for j, h_item in enumerate(hyp):
            ins_cost = curr_row[j] + 1
            del_cost = prev_row[j + 1] + 1
            sub_cost = prev_row[j] + (0 if r_item == h_item else 1)
            curr_row.append(min(ins_cost, del_cost, sub_cost))
        prev_row = curr_row
    return prev_row[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate on normalized CW transcripts."""
    ref_norm = CwTokenizer.normalize_text(reference)
    hyp_norm = CwTokenizer.normalize_text(hypothesis)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return float(edit_distance(ref_norm, hyp_norm)) / float(len(ref_norm))


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate on normalized CW transcripts."""
    ref_words = CwTokenizer.normalize_text(reference).split()
    hyp_words = CwTokenizer.normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return float(edit_distance(ref_words, hyp_words)) / float(len(ref_words))


def accumulate_error_stats(
    pairs: Sequence[tuple[str, str]],
) -> ErrorStats:
    """Compute micro-averaged CER and WER statistics over (ref, hyp) pairs."""
    c_edits = 0
    r_chars = 0
    w_edits = 0
    r_words = 0
    for ref_raw, hyp_raw in pairs:
        ref_norm = CwTokenizer.normalize_text(ref_raw)
        hyp_norm = CwTokenizer.normalize_text(hyp_raw)
        c_edits += edit_distance(ref_norm, hyp_norm)
        r_chars += len(ref_norm)

        ref_w = ref_norm.split()
        hyp_w = hyp_norm.split()
        w_edits += edit_distance(ref_w, hyp_w)
        r_words += len(ref_w)
    return ErrorStats(
        char_edits=c_edits,
        ref_chars=r_chars,
        word_edits=w_edits,
        ref_words=r_words,
    )
