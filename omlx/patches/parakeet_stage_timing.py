# SPDX-License-Identifier: Apache-2.0
"""Per-stage wall-time instrumentation for the Parakeet STT path.

The RTFx gap against FluidAudio's CoreML Parakeet needs a stage breakdown
the backend does not expose: file decode (``load``), resample to 16 kHz,
log-mel features (``mel``), the Conformer ``encoder``, the greedy TDT/RNNT
``decoder`` loop, and ``post`` (token -> sentence assembly + chunk merges).

Timers are attached to the loaded model instance in ``STTEngine.start()`` via
``ensure_parakeet_stage_timers`` and drained per transcribe with
``take_stage_times``.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# Counters for the model currently inside generate()/decode() on this thread.
# Falls back to a shared bucket so out-of-band calls (the diarize path's
# load_audio in stt.py) still land somewhere.
_current = threading.local()
_global_rec: dict[str, float] = {}


def _rec() -> dict[str, float]:
    rec = getattr(_current, "rec", None)
    return rec if rec is not None else _global_rec


class _Timer:
    """Wrap a callable; elapsed wall time lands in the active recorder."""

    def __init__(self, inner: Any, stage: str):
        self._inner = inner
        self._stage = stage

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        t0 = time.monotonic()
        try:
            return self._inner(*args, **kwargs)
        finally:
            rec = _rec()
            rec[self._stage] = rec.get(self._stage, 0.0) + time.monotonic() - t0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _wrap_attr(obj: Any, name: str, stage: str) -> None:
    inner = getattr(obj, name, None)
    if callable(inner) and not isinstance(inner, _Timer):
        setattr(obj, name, _Timer(inner, stage))


def _scoped(rec: dict[str, float], key: str, fn: Any) -> Any:
    def run(*args: Any, **kwargs: Any) -> Any:
        prev = getattr(_current, "rec", None)
        _current.rec = rec
        t0 = time.monotonic()
        try:
            return fn(*args, **kwargs)
        finally:
            rec[key] = rec.get(key, 0.0) + time.monotonic() - t0
            _current.rec = prev

    return run


def ensure_parakeet_stage_timers(model: Any) -> bool:
    """Attach stage timers to a Parakeet model instance. No-op elsewhere."""
    if not type(model).__module__.startswith("mlx_audio.stt.models.parakeet"):
        return False
    if getattr(model, "_stage_timers", None) is not None:
        return True

    import importlib

    utils_mod = importlib.import_module("mlx_audio.stt.utils")
    resample_mod = importlib.import_module("mlx_audio.resample")
    parakeet_mod = importlib.import_module(
        "mlx_audio.stt.models.parakeet.parakeet"
    )

    rec: dict[str, float] = {}
    model._stage_timers = rec

    # Module-level call sites shared by the TDT/RNNT/CTC decode paths.
    _wrap_attr(utils_mod, "load_audio", "load_raw")
    _wrap_attr(parakeet_mod, "load_audio", "load_raw")
    _wrap_attr(resample_mod, "resample_audio_chunks", "resample")
    _wrap_attr(parakeet_mod, "tokens_to_sentences", "post_in_decode")
    _wrap_attr(parakeet_mod, "sentences_to_result", "post_in_decode")
    _wrap_attr(parakeet_mod, "merge_longest_contiguous", "post_merge")
    _wrap_attr(parakeet_mod, "merge_longest_common_subsequence", "post_merge")

    # Instance call sites.
    model._log_mel_spectrogram = _Timer(model._log_mel_spectrogram, "mel")
    model.encoder = _Timer(model.encoder, "encoder")
    model.generate = _scoped(rec, "generate", model.generate)
    model.stream_generate = _scoped(rec, "generate", model.stream_generate)
    model.decode = _scoped(rec, "decode", model.decode)
    model.decode_chunk = _scoped(rec, "decode_chunk", model.decode_chunk)
    return True


def take_stage_times(model: Any) -> dict[str, float] | None:
    """Drain and reset the model's accumulated stage times (milliseconds).

    Returns None for non-Parakeet models or before instrumentation ran.
    ``decoder`` is decode() minus the encoder call and in-decode sentence
    assembly; ``load`` is the file decode minus resampling; ``post`` is
    sentence assembly plus chunk merges. Anything unaccounted (array
    conversion, token bookkeeping, merge offsetting) stays out of the table.
    """
    global _global_rec
    rec = getattr(model, "_stage_timers", None)
    if rec is None and not _global_rec:
        return None
    out = dict(rec or {})
    if rec is not None:
        rec.clear()
    for k, v in _global_rec.items():
        out[k] = out.get(k, 0.0) + v
    _global_rec = {}

    load_raw = out.pop("load_raw", 0.0)
    resample = out.pop("resample", 0.0)
    post_in_decode = out.pop("post_in_decode", 0.0)
    post_merge = out.pop("post_merge", 0.0)
    decode_scope = out.pop("decode", 0.0)
    encoder = out.pop("encoder", 0.0)
    out.pop("generate", None)
    out.pop("decode_chunk", None)

    ms = {
        "load": max(load_raw - resample, 0.0),
        "resample": resample,
        "mel": out.pop("mel", 0.0),
        "encoder": encoder,
        "decoder": max(decode_scope - encoder - post_in_decode, 0.0),
        "post": post_in_decode + post_merge,
    }
    return {k: round(v * 1000.0, 2) for k, v in ms.items()}
