"""Transformer-based NER using fine-tuned BERT/RoBERTa.

Fine-tunes a pretrained transformer model for token classification
(NER). Uses the HuggingFace transformers library.

Usage:
    python transformer_ner.py --model bert-base-uncased --epochs 5
"""

import argparse
import sys
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class NERDataset(Dataset):
    """Simple NER dataset for token classification."""

    def __init__(self, texts: List[List[str]], labels: List[List[str]], tokenizer, label2id: Dict, max_len: int = 128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        words = self.texts[idx]
        tags = self.labels[idx]

        encoding = self.tokenizer(
            words,
            is_split_into_words=True,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Align labels with tokenized input
        word_ids = encoding.word_ids()
        label_ids = []
        previous_word_idx = None

        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                label_ids.append(self.label2id.get(tags[word_idx], 0))
            else:
                # Subword token — use I- version or ignore
                label_ids.append(-100)
            previous_word_idx = word_idx

        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(label_ids),
        }


class TransformerNER(nn.Module):
    """Fine-tuned transformer for token classification."""

    def __init__(self, model_name: str, num_labels: int, dropout: float = 0.1):
        super().__init__()
        from transformers import AutoModel

        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_size = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        sequence_output = self.dropout(outputs.last_hidden_state)
        logits = self.classifier(sequence_output)

        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))

        return loss, logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    args = parser.parse_args()

    print(f"Fine-tuning {args.model} for NER")

    # Example label set for financial NER
    labels = ["O", "B-ORG", "I-ORG", "B-MONEY", "I-MONEY", "B-DATE", "I-DATE", "B-REG", "I-REG"]
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    print(f"Labels: {labels}")
    print(f"To train on your data, provide CoNLL-format files.")
    print(f"Model: {args.model}, Epochs: {args.epochs}, LR: {args.lr}")


if __name__ == "__main__":
    main()
