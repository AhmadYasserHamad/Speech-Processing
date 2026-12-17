"""Word timestamps and word confidence for Whisper transcripts (used by the demo app, 1C6).

Our checkpoints were fine-tuned with ``<|notimestamps|>``, so their timestamp tokens were never
trained. Word times come instead from the decoder's cross-attention, as in OpenAI's Whisper
(``whisper/timing.py``): a handful of "alignment heads" attend to the audio frames being
spoken while each token is predicted. Their attention weights, normalised per frame and
median-filtered, form a token-by-frame score matrix, and dynamic time warping (DTW) finds
the monotonic path through it. The frame where the path first reaches a token is that
token's start time; a word starts at its first token and ends where the next word starts.

Word confidence is the mean probability of the word's tokens under the model (the
transcript-level confidence in ``transcriber.py`` is exp(mean token log-probability)).

The model must be loaded with ``attn_implementation="eager"``: SDPA attention does not
return attention weights.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.ndimage import median_filter

FRAMES_PER_SECOND = 50  # Whisper encoder: one frame per 20 ms
MEDFILT_WIDTH = 7
_REPLACEMENT_CHAR = "�"  # what a partial UTF-8 byte sequence decodes to


@dataclass
class WordTiming:
    text: str
    start: float
    end: float
    confidence: float
    tokens: List[int] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        return {"text": self.text, "start": round(self.start, 3), "end": round(self.end, 3),
                "confidence": round(float(self.confidence), 4)}


def alignment_heads(model) -> List[Tuple[int, int]]:
    """(layer, head) pairs whose cross-attention follows the audio (from generation_config)."""
    cfg = model.config
    heads = [(int(layer), int(head)) for layer, head in getattr(model.generation_config, "alignment_heads", None) or []
             if int(layer) < cfg.decoder_layers and int(head) < cfg.decoder_attention_heads]
    if heads:
        return heads
    # None saved (or not for this architecture): OpenAI's default, every head of the upper
    # half of the decoder.
    return [(layer, head) for layer in range(cfg.decoder_layers // 2, cfg.decoder_layers)
            for head in range(cfg.decoder_attention_heads)]


def split_words(tokenizer, tokens: Sequence[int], eot_id: int) -> Tuple[List[str], List[List[int]]]:
    """Group token ids into words.

    Whisper's byte-level BPE can split one Arabic letter across two tokens, so tokens are
    first grouped until they decode to whole characters, then the groups are joined into
    words: a group starting with a space, a special token or a punctuation mark starts a new
    word."""
    decode = lambda ids: tokenizer.decode(list(ids), skip_special_tokens=False,  # noqa: E731
                                          clean_up_tokenization_spaces=False)
    full = decode(tokens)
    pieces: List[str] = []
    piece_tokens: List[List[int]] = []
    current: List[int] = []
    offset = 0
    for token in tokens:
        current.append(token)
        text = decode(current)
        if _REPLACEMENT_CHAR not in text or full[offset + text.index(_REPLACEMENT_CHAR)] == _REPLACEMENT_CHAR:
            pieces.append(text)
            piece_tokens.append(current)
            offset += len(text)
            current = []
    words: List[str] = []
    word_tokens: List[List[int]] = []
    for text, ids in zip(pieces, piece_tokens):
        special = ids[0] >= eot_id
        if special or text.startswith(" ") or text.strip() in string.punctuation or not words:
            words.append(text)
            word_tokens.append(list(ids))
        else:
            words[-1] += text
            word_tokens[-1].extend(ids)
    return words, word_tokens


def dtw(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Minimum-cost monotonic path through ``cost`` (tokens x frames).

    Returns (token_indices, frame_indices) along the path, as in OpenAI's ``dtw_cpu``."""
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    trace = np.full((n + 1, m + 1), -1, dtype=np.int8)
    for j in range(1, m + 1):
        for i in range(1, n + 1):
            diag, up, left = acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1]
            if diag < up and diag < left:
                best, step = diag, 0
            elif up < diag and up < left:
                best, step = up, 1
            else:
                best, step = left, 2
            acc[i, j] = cost[i - 1, j - 1] + best
            trace[i, j] = step
    trace[0, :] = 2
    trace[:, 0] = 1
    i, j = n, m
    path = []
    while i > 0 or j > 0:
        path.append((i - 1, j - 1))
        step = trace[i, j]
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path_arr = np.array(path[::-1]).T
    return path_arr[0], path_arr[1]


def _cap_edge_words(words: List[WordTiming]) -> None:
    """Attention often stretches the first/last word over leading/trailing silence; cap
    them at twice the median word length (OpenAI applies the same correction)."""
    durations = np.array([w.end - w.start for w in words])
    durations = durations[durations > 0]
    if len(durations) == 0:
        return
    max_len = 2 * min(0.7, float(np.median(durations)))
    if words[0].end - words[0].start > max_len:
        words[0].start = words[0].end - max_len
    if words[-1].end - words[-1].start > max_len:
        words[-1].end = words[-1].start + max_len


@torch.inference_mode()
def word_timings(model, tokenizer, encoder_state: torch.Tensor, prompt: Sequence[int],
                 tokens: Sequence[int], eot_id: int, duration_s: float, offset_s: float = 0.0,
                 autocast=None) -> List[WordTiming]:
    """Words of one decoded input with start/end times (seconds, plus ``offset_s``) and confidence.

    ``encoder_state``: (frames, d_model) encoder output for this input; ``prompt``: the decoder
    prompt (sot, language, task, notimestamps); ``tokens``: the decoded text tokens."""
    tokens = [int(t) for t in tokens]
    if not tokens:
        return []
    ids = torch.tensor([list(prompt) + tokens + [eot_id]], device=encoder_state.device)
    enc = encoder_state.unsqueeze(0) if encoder_state.dim() == 2 else encoder_state
    ctx = autocast() if autocast is not None else torch.autocast("cpu", enabled=False)
    with ctx:
        out = model.model.decoder(input_ids=ids, encoder_hidden_states=enc, output_attentions=True,
                                  use_cache=False, return_dict=True)
        logits = model.proj_out(out.last_hidden_state)[0].float()
    if not out.cross_attentions or out.cross_attentions[0] is None:
        raise RuntimeError("No cross-attention weights: load the model with attn_implementation='eager'")

    p = len(prompt)
    # Probability of each text token, among text tokens only (as OpenAI's timing code does).
    probs = torch.softmax(logits[p - 1 : p - 1 + len(tokens), :eot_id], dim=-1)
    token_probs = probs[torch.arange(len(tokens)), torch.tensor(tokens)].cpu().numpy()

    n_frames = int(min(enc.shape[1], max(1, round(duration_s * FRAMES_PER_SECOND))))
    weights = torch.stack([out.cross_attentions[layer][0, head].float()
                           for layer, head in alignment_heads(model)])  # heads x positions x frames
    weights = weights[:, :, :n_frames]
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-10)  # softmax over real audio only
    std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
    weights = ((weights - mean) / std.clamp_min(1e-10)).cpu().numpy()
    if n_frames >= MEDFILT_WIDTH:
        weights = median_filter(weights, size=(1, 1, MEDFILT_WIDTH), mode="nearest")
    matrix = weights.mean(axis=0)[p - 1 : -1]  # rows predicting each text token, then end-of-text
    token_idx, frame_idx = dtw(-matrix.astype(np.float64))

    words, word_tokens = split_words(tokenizer, tokens + [eot_id], eot_id)
    if len(word_tokens) <= 1:
        return []
    bounds = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))
    jumps = np.pad(np.diff(token_idx), (1, 0), constant_values=1).astype(bool)
    jump_times = frame_idx[jumps] / FRAMES_PER_SECOND
    result = []
    for k, (word, ids) in enumerate(zip(words[:-1], word_tokens[:-1])):
        start, end = float(jump_times[bounds[k]]), float(jump_times[bounds[k + 1]])
        conf = float(np.mean(token_probs[bounds[k] : bounds[k + 1]]))
        result.append(WordTiming(word.strip(), start, max(end, start), conf, list(ids)))
    result = [w for w in result if w.text]
    if result:
        _cap_edge_words(result)
    for w in result:
        w.start = round(min(max(w.start, 0.0), duration_s) + offset_s, 3)
        w.end = round(min(max(w.end, 0.0), duration_s) + offset_s, 3)
    return result


def merge_confidence(words: Sequence[WordTiming]) -> Optional[float]:
    """Mean word confidence, or None without words."""
    return float(np.mean([w.confidence for w in words])) if words else None


def snap_to_speech(words: List[WordTiming], regions: Sequence[Tuple[float, float]],
                   min_gap_s: float = 0.25, slack_s: float = 0.3) -> None:
    """Move word edges out of the pauses found by the energy detector.

    Attention-based times are reliable inside speech but tend to stretch a word over the
    silence before or after it. A word that starts just before a pause and runs past it
    starts when speech resumes; one that ends inside a pause ends where the pause begins."""
    gaps = [(a[1], b[0]) for a, b in zip(regions, regions[1:]) if b[0] - a[1] >= min_gap_s]
    for g0, g1 in gaps:
        for w in words:
            if w.start < g1 < w.end and w.start >= g0 - slack_s:
                w.start = round(g1, 3)
            elif w.start < g0 < w.end and w.end <= g1 + slack_s:
                w.end = round(g0, 3)
