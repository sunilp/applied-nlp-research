"""BiLSTM with Self-Attention for Text Classification.

Bidirectional LSTM captures sequential context in both directions.
Self-attention weights the hidden states to focus on the most
relevant parts of the text for classification.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class Attention(nn.Module):
    """Additive attention mechanism."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len) — 1 for real tokens, 0 for padding
        Returns:
            context: (batch, hidden_dim) — weighted sum of hidden states
        """
        energy = self.v(torch.tanh(self.W(hidden_states)))  # (batch, seq_len, 1)
        energy = energy.squeeze(-1)  # (batch, seq_len)

        if mask is not None:
            energy = energy.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(energy, dim=1)  # (batch, seq_len)
        context = (hidden_states * weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden_dim)
        return context


class BiLSTMAttention(nn.Module):
    """BiLSTM + Attention for text classification.

    Architecture:
    1. Embedding
    2. Bidirectional LSTM
    3. Self-attention over all hidden states
    4. Linear classifier on attended representation
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        hidden_dim: int = 256,
        num_classes: int = 4,
        num_layers: int = 2,
        dropout: float = 0.5,
        pretrained_embeddings: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim // 2,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.attention = Attention(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = (x != 0).float()

        embedded = self.dropout(self.embedding(x))
        lstm_out, _ = self.lstm(embedded)  # (batch, seq_len, hidden_dim)
        attended = self.attention(lstm_out, mask)  # (batch, hidden_dim)
        return self.fc(self.dropout(attended))

