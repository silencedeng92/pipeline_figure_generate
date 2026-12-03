# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2026 silencedeng92
# Portions adapted from PaperBanana (Copyright 2026 Google LLC).
# Based on agents/retriever_agent.py at 9ceea03, with per-reference byte limits.
"""Build a bounded PaperBanana retrieval prompt from the full reference pool."""

_CANDIDATE_POOL_BYTES = 96 * 1024


def _excerpt(text: str, byte_limit: int) -> str:
    return " ".join(text.split()).encode("utf-8")[:byte_limit].decode("utf-8", errors="ignore").rstrip()


def build_retrieval_prompt(data: dict, config: dict, references: list[dict]) -> str:
    if not references:
        raise ValueError("PaperBananaBench contains no diagram references")

    caption_label, method_label = config["target_labels"]
    id_label, ref_caption_label, ref_method_label = config["candidate_labels"]
    parts = [
        f"**Target Input**\n- {caption_label}: {data['visual_intent']}\n"
        f"- {method_label}: {data['content']}\n\n**Candidate Pool**\n"
    ]
    per_reference = _CANDIDATE_POOL_BYTES // len(references)
    for index, reference in enumerate(references, start=1):
        heading = f"Candidate {config['candidate_type']} {index}:\n- {id_label}: {reference['id']}\n"
        caption_prefix = f"- {ref_caption_label}: "
        method_prefix = f"- {ref_method_label}: "
        overhead = len(f"{heading}{caption_prefix}\n{method_prefix}\n\n".encode("utf-8"))
        remaining = max(0, per_reference - overhead)
        caption = _excerpt(reference["visual_intent"], remaining * 2 // 3)
        method = _excerpt(reference["content"], remaining - len(caption.encode("utf-8")))
        parts.append(f"{heading}{caption_prefix}{caption}\n{method_prefix}{method}\n\n")

    parts.append(f"Now, based on the Target Input and the Candidate Pool, {config['instruction_suffix']}")
    return "".join(parts)
