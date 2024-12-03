"""Fine-tuned Transformer for Text Classification.

Uses a pretrained transformer (BERT, RoBERTa, DistilBERT) with
a classification head on the [CLS] token output.

Usage:
    python transformer_cls.py --model distilbert-base-uncased --epochs 3
"""

import argparse
import sys

import torch
import torch.nn as nn
from typing import Optional


class TransformerClassifier(nn.Module):
    """Pretrained transformer + linear classification head."""

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_classes: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        from transformers import AutoModel

        self.transformer = AutoModel.from_pretrained(model_name)
        hidden_size = self.transformer.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)

        # Use [CLS] token representation
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_output))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--dataset", default="ag_news")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    print(f"Fine-tuning {args.model} on {args.dataset}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}")
    print("To train: load your dataset, create DataLoaders, and run the training loop.")


if __name__ == "__main__":
    main()
