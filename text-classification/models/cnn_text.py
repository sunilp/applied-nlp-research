"""CNN for Text Classification (Kim 2014).

Multiple parallel convolution filters of different sizes capture
n-gram features. Max-over-time pooling selects the most important
feature from each filter. Simple, fast, and surprisingly effective.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class TextCNN(nn.Module):
    """Multi-channel CNN for text classification.

    Architecture:
    1. Embedding layer
    2. Parallel Conv1D with different kernel sizes (captures 2/3/4/5-grams)
    3. Max-over-time pooling per channel
    4. Concatenate + dropout + linear classifier
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        num_classes: int = 4,
        num_filters: int = 100,
        filter_sizes: List[int] = None,
        dropout: float = 0.5,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        filter_sizes = filter_sizes or [2, 3, 4, 5]

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, kernel_size=fs, padding=fs // 2)
            for fs in filter_sizes
        ])

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len) — token IDs
        Returns:
            (batch, num_classes) — logits
        """
        embedded = self.embedding(x).permute(0, 2, 1)  # (batch, embed_dim, seq_len)

        conv_outputs = []
        for conv in self.convs:
            c = F.relu(conv(embedded))  # (batch, num_filters, seq_len)
            pooled = c.max(dim=2).values  # (batch, num_filters) — max-over-time
            conv_outputs.append(pooled)

        concatenated = torch.cat(conv_outputs, dim=1)  # (batch, num_filters * num_kernels)
        dropped = self.dropout(concatenated)
        return self.fc(dropped)
