from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .mask_builder import build_render_twice_diff_mask
from .message_normalizer import normalize_messages_for_qwen


class QwenSFTMessageDataset:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.rows[idx]


class QwenSFTTokenizedDataset:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        return {
            "input_ids": list(row.get("input_ids", [])),
            "attention_mask": list(row.get("attention_mask", [])),
            "labels": list(row.get("labels", [])),
        }


@dataclass
class QwenSFTDataCollator:
    tokenizer: Any
    max_length: int
    truncate_long_examples: bool = False

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for feature in features:
            messages = normalize_messages_for_qwen(feature.get("messages", []))
            metadata = feature.get("metadata", {})
            target_assistant_indices = None
            if isinstance(metadata, dict):
                candidate_indices = metadata.get("target_assistant_turn_indices")
                if isinstance(candidate_indices, list) and all(isinstance(x, int) for x in candidate_indices):
                    target_assistant_indices = list(candidate_indices)
            tokenized = build_render_twice_diff_mask(
                self.tokenizer,
                messages,
                max_length=self.max_length,
                truncate_long_examples=self.truncate_long_examples,
                target_assistant_indices=target_assistant_indices,
            )
            batch_input_ids.append(list(tokenized["input_ids"]))
            batch_attention_mask.append(list(tokenized["attention_mask"]))
            batch_labels.append(list(tokenized["labels"]))

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id or 0

        max_batch_len = max(len(ids) for ids in batch_input_ids)
        padded_input_ids: list[list[int]] = []
        padded_attention_mask: list[list[int]] = []
        padded_labels: list[list[int]] = []
        for input_ids, attention_mask, labels in zip(batch_input_ids, batch_attention_mask, batch_labels):
            pad_len = max_batch_len - len(input_ids)
            padded_input_ids.append(input_ids + [pad_token_id] * pad_len)
            padded_attention_mask.append(attention_mask + [0] * pad_len)
            padded_labels.append(labels + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


@dataclass
class QwenSFTTokenizedCollator:
    pad_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_batch_len = max(len(feature["input_ids"]) for feature in features)
        padded_input_ids: list[list[int]] = []
        padded_attention_mask: list[list[int]] = []
        padded_labels: list[list[int]] = []

        for feature in features:
            input_ids = list(feature.get("input_ids", []))
            attention_mask = list(feature.get("attention_mask", [1] * len(input_ids)))
            labels = list(feature.get("labels", [-100] * len(input_ids)))

            pad_len = max_batch_len - len(input_ids)
            padded_input_ids.append(input_ids + [self.pad_token_id] * pad_len)
            padded_attention_mask.append(attention_mask + [0] * pad_len)
            padded_labels.append(labels + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attention_mask, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }
