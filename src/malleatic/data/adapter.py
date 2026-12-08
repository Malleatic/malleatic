from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator
import torch
from datasets import Dataset, IterableDataset, load_dataset
from transformers import PreTrainedTokenizerBase


class DatasetFormat(str, Enum):
    CHAT = "chat"
    INSTRUCTION = "instruction"
    PREFERENCE = "preference"
    PROMPT_ONLY = "prompt_only"
    RAW_TEXT = "raw_text"


class DataAdapter:
    """
    Universal, schema-agnostic data adapter for Malleatic trainers.
    Automatically detects dataset structure and normalizes inputs into tokenized tensors
    with proper loss masking.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        max_seq_len: int = 4096,
        mask_prompt_loss: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.mask_prompt_loss = mask_prompt_loss

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @staticmethod
    def load(source: str | Path | Dataset | IterableDataset | Iterable[dict[str, Any]]) -> Iterable[dict[str, Any]]:
        """Load data seamlessly from a file path, HF Hub ID, Dataset, or Python iterable."""
        if isinstance(source, (Dataset, IterableDataset)):
            return source

        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.exists():
                ext = path.suffix.lower()
                if ext in {".jsonl", ".json"}:
                    return load_dataset("json", data_files=str(path), split="train")
                if ext == ".parquet":
                    return load_dataset("parquet", data_files=str(path), split="train")
                if ext == ".csv":
                    return load_dataset("csv", data_files=str(path), split="train")
                if ext == ".txt":
                    lines = [{"text": line.strip()} for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                    return Dataset.from_list(lines)
                raise ValueError(f"Unsupported local file format: '{ext}'")
            # Treat string as a Hugging Face Hub dataset identifier
            return load_dataset(str(source), split="train")

        if isinstance(source, Iterable):
            return list(source)

        raise TypeError(f"Unsupported data source type: {type(source)}")

    @staticmethod
    def detect_format(sample: dict[str, Any]) -> DatasetFormat:
        """Infer dataset schema from a single sample dictionary."""
        keys = set(sample.keys())

        if "messages" in keys or "conversations" in keys:
            return DatasetFormat.CHAT
        if "chosen" in keys and "rejected" in keys:
            return DatasetFormat.PREFERENCE
        if "instruction" in keys and ("output" in keys or "response" in keys):
            return DatasetFormat.INSTRUCTION
        if "prompt" in keys and len(keys) == 1:
            return DatasetFormat.PROMPT_ONLY
        if "text" in keys:
            return DatasetFormat.RAW_TEXT

        raise ValueError(
            f"Could not infer dataset format from keys: {sorted(keys)}. "
            "Expected one of: 'messages', 'chosen'+'rejected', 'instruction'+'output', 'prompt', or 'text'."
        )

    @staticmethod
    def _normalize_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
        """Normalize OpenAI ('role'/'content') and ShareGPT ('from'/'value') formats."""
        raw_msgs = sample.get("messages") or sample.get("conversations") or []
        role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}

        normalized: list[dict[str, str]] = []
        for msg in raw_msgs:
            role = msg.get("role") or msg.get("from") or "user"
            content = msg.get("content") or msg.get("value") or ""
            normalized.append({"role": role_map.get(role, role), "content": content})
        return normalized

    def _tokenize_chat(self, messages: list[dict[str, str]]) -> dict[str, torch.Tensor]:
        """Tokenize multi-turn chat and mask non-assistant tokens with -100."""
        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        tokenized = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"][0]
        attention_mask = tokenized["attention_mask"][0]
        labels = input_ids.clone()

        if self.mask_prompt_loss and len(messages) >= 2 and messages[-1]["role"] == "assistant":
            prompt_only = self.tokenizer.apply_chat_template(
                messages[:-1], tokenize=False, add_generation_prompt=True
            )
            prompt_ids = self.tokenizer(
                prompt_only,
                truncation=True,
                max_length=self.max_seq_len,
                return_tensors="pt",
            )["input_ids"][0]
            prompt_len = min(len(prompt_ids), len(labels))
            labels[:prompt_len] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def _tokenize_raw_text(self, text: str) -> dict[str, torch.Tensor]:
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        input_ids = tokenized["input_ids"][0]
        return {
            "input_ids": input_ids,
            "attention_mask": tokenized["attention_mask"][0],
            "labels": input_ids.clone(),
        }

    def format_sample(self, sample: dict[str, Any], fmt: DatasetFormat | None = None) -> dict[str, Any]:
        """Convert a single raw record into standardized model-ready tensors."""
        detected = fmt or self.detect_format(sample)

        if detected == DatasetFormat.CHAT:
            return self._tokenize_chat(self._normalize_messages(sample))

        if detected == DatasetFormat.INSTRUCTION:
            user_text = sample["instruction"]
            if sample.get("input"):
                user_text = f"{user_text}\n\n{sample['input']}"
            assistant_text = sample.get("output") or sample.get("response") or ""
            messages = [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
            return self._tokenize_chat(messages)

        if detected == DatasetFormat.RAW_TEXT:
            return self._tokenize_raw_text(sample["text"])

        if detected == DatasetFormat.PREFERENCE:
            chosen_msg = sample["chosen"] if isinstance(sample["chosen"], list) else [{"role": "assistant", "content": sample["chosen"]}]
            rejected_msg = sample["rejected"] if isinstance(sample["rejected"], list) else [{"role": "assistant", "content": sample["rejected"]}]
            if "prompt" in sample:
                prompt_msg = [{"role": "user", "content": sample["prompt"]}]
                chosen_msg = prompt_msg + chosen_msg
                rejected_msg = prompt_msg + rejected_msg
            return {
                "chosen": self._tokenize_chat(chosen_msg),
                "rejected": self._tokenize_chat(rejected_msg),
            }

        if detected == DatasetFormat.PROMPT_ONLY:
            prompt_ids = self.tokenizer(
                sample["prompt"],
                truncation=True,
                max_length=self.max_seq_len,
                return_tensors="pt",
            )["input_ids"][0]
            return {"prompt_input_ids": prompt_ids}

        raise ValueError(f"Unhandled dataset format: {detected}")

    def stream(self, source: Any) -> Iterator[dict[str, Any]]:
        """Yield formatted examples lazily with one-time schema detection."""
        dataset = self.load(source)
        detected_format: DatasetFormat | None = None

        for sample in dataset:
            if detected_format is None:
                detected_format = self.detect_format(sample)
            yield self.format_sample(sample, fmt=detected_format)
