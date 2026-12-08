"""
question_answering_engine.py - extractive question answering on top of a fine-tuned
Hugging Face model.

Why a custom engine instead of transformers.pipeline("question-answering")?
The notebook ran on transformers 5.x, where the QA pipeline is no longer in
SUPPORTED_TASKS. This engine only needs AutoTokenizer and
AutoModelForQuestionAnswering, so it runs on both 4.x and 5.x and also gives
us what the brief asks for: ranked candidates, confidence scores, several
passages, and long-passage handling.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, asdict
from typing import Optional

import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

log = logging.getLogger("question_answering_engine")

MAX_LENGTH = 384          # same as the notebook
STRIDE = 128              # same as the notebook
N_BEST = 20               # start/end candidates considered per window
MAX_ANSWER_TOKENS = 30    # longest answer span, in tokens
POOL_SIZE = 50            # candidates kept for confidence normalisation
BATCH_SIZE = 8            # windows per forward pass


@dataclass
class Answer:
    rank: int
    text: str
    confidence: float     # 0..1, share of probability among candidate spans
    score: float          # raw start+end logit sum (evidence strength)
    context_index: int    # which passage the answer came from
    start: int            # character offsets inside that passage
    end: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["confidence"] = round(d["confidence"], 4)
        d["score"] = round(d["score"], 3)
        return d


class QAEngine:
    def __init__(self, model_path: str, fallback_model: Optional[str] = None,
                 device: Optional[str] = None):
        self.requested_path = model_path
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.source = "fine-tuned"
        self.model_name = model_path

        if os.path.isdir(model_path):
            to_load = model_path
        elif fallback_model:
            log.warning("Model folder %r not found, falling back to %r",
                        model_path, fallback_model)
            to_load, self.source, self.model_name = (
                fallback_model, "fallback", fallback_model)
        else:
            raise FileNotFoundError(
                f"Model folder {model_path!r} not found. Copy your saved "
                "model there or set QA_MODEL_PATH.")

        self.tokenizer = AutoTokenizer.from_pretrained(to_load)
        if not getattr(self.tokenizer, "is_fast", False):
            raise RuntimeError("A fast tokenizer is required for offsets.")
        self.model = AutoModelForQuestionAnswering.from_pretrained(to_load)
        self.model.to(self.device).eval()
        self.model_type = self.model.config.model_type

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        return {
            "model": self.model_name,
            "source": self.source,
            "architecture": self.model_type,
            "device": str(self.device),
            "max_length": MAX_LENGTH,
            "stride": STRIDE,
        }

    # ---------------------------------------------------------------- answer
    @torch.no_grad()
    def answer(self, question: str, contexts: list[str], top_k: int = 3) -> dict:
        t0 = time.perf_counter()
        question = question.strip()
        contexts = [c for c in contexts]

        # 1. Tokenise question + every passage into overlapping windows.
        enc = self.tokenizer(
            [question] * len(contexts), contexts,
            max_length=MAX_LENGTH, truncation="only_second", stride=STRIDE,
            return_overflowing_tokens=True, return_offsets_mapping=True,
            padding=True, return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        sample_map = enc.pop("overflow_to_sample_mapping").tolist()
        n_windows = enc["input_ids"].shape[0]

        # Only context tokens may be part of an answer.
        context_mask = torch.zeros_like(enc["input_ids"], dtype=torch.bool)
        for w in range(n_windows):
            seq_ids = enc.sequence_ids(w)
            for t, s in enumerate(seq_ids):
                if s == 1:
                    context_mask[w, t] = True

        model_inputs = {k: v for k, v in enc.items()
                        if k in ("input_ids", "attention_mask", "token_type_ids")}
        if self.model_type in ("distilbert", "roberta"):
            model_inputs.pop("token_type_ids", None)

        # 2. Contextual encoding -> start/end logits for every window.
        starts, ends = [], []
        for i in range(0, n_windows, BATCH_SIZE):
            batch = {k: v[i:i + BATCH_SIZE].to(self.device)
                     for k, v in model_inputs.items()}
            out = self.model(**batch)
            starts.append(out.start_logits.cpu())
            ends.append(out.end_logits.cpu())
        start_logits = torch.cat(starts)
        end_logits = torch.cat(ends)

        # 3. Candidate spans: best start/end pairs in every window.
        neg_inf = torch.finfo(start_logits.dtype).min
        start_logits = start_logits.masked_fill(~context_mask, neg_inf)
        end_logits = end_logits.masked_fill(~context_mask, neg_inf)

        best: dict[tuple, tuple] = {}   # (ctx, char_start, char_end) -> score
        for w in range(n_windows):
            ctx_idx = sample_map[w]
            s_top = torch.topk(start_logits[w], min(N_BEST, start_logits.shape[1])).indices.tolist()
            e_top = torch.topk(end_logits[w], min(N_BEST, end_logits.shape[1])).indices.tolist()
            for s in s_top:
                if not context_mask[w, s]:
                    continue
                for e in e_top:
                    if not context_mask[w, e] or e < s or e - s + 1 > MAX_ANSWER_TOKENS:
                        continue
                    cs, ce = offsets[w, s, 0].item(), offsets[w, e, 1].item()
                    if ce <= cs:
                        continue
                    score = start_logits[w, s].item() + end_logits[w, e].item()
                    key = (ctx_idx, cs, ce)
                    if key not in best or score > best[key]:
                        best[key] = score

        # 4. Rank, drop overlapping duplicates, normalise confidence.
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:POOL_SIZE]
        if ranked:
            scores = torch.tensor([s for _, s in ranked])
            probs = torch.softmax(scores, dim=0).tolist()
        else:
            probs = []

        answers: list[Answer] = []
        kept: list[tuple] = []
        for ((ctx_idx, cs, ce), score), prob in zip(ranked, probs):
            if any(k[0] == ctx_idx and cs < k[2] and ce > k[1] for k in kept):
                continue            # overlaps a higher-ranked answer
            kept.append((ctx_idx, cs, ce))
            answers.append(Answer(
                rank=len(answers) + 1,
                text=contexts[ctx_idx][cs:ce],
                confidence=prob, score=score,
                context_index=ctx_idx, start=cs, end=ce,
            ))
            if len(answers) == top_k:
                break

        # Re-normalise over the answers actually returned would hide how
        # unsure the model is, so confidence stays relative to the pool.
        return {
            "answers": [a.to_dict() for a in answers],
            "windows": n_windows,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
