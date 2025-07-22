"""BiLSTM-CRF for Named Entity Recognition.

A sequence labeling model that combines bidirectional LSTMs for
contextual feature extraction with a CRF layer for globally
optimal tag sequences.

The CRF layer is critical for NER: it learns transition constraints
(e.g., I-ORG can follow B-ORG but not B-MONEY) that the LSTM alone
would need to learn implicitly.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple


class CRF(nn.Module):
    """Conditional Random Field layer for sequence labeling.

    Implements the forward algorithm for computing the partition function
    and Viterbi decoding for finding the best tag sequence.
    """

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        # Transition matrix: transitions[i][j] = score of transitioning from tag i to tag j
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute negative log-likelihood of the tag sequence.

        Args:
            emissions: (batch, seq_len, num_tags) — emission scores from BiLSTM
            tags: (batch, seq_len) — gold tag sequence
            mask: (batch, seq_len) — 1 for real tokens, 0 for padding
        Returns:
            Scalar loss (negative log-likelihood)
        """
        if mask is None:
            mask = torch.ones_like(tags, dtype=torch.bool)

        gold_score = self._score_sentence(emissions, tags, mask)
        forward_score = self._forward_algorithm(emissions, mask)
        return (forward_score - gold_score).mean()

    def _forward_algorithm(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute log partition function using forward algorithm."""
        batch, seq_len, num_tags = emissions.shape

        # Initialize: start_transitions + first emission
        score = self.start_transitions + emissions[:, 0]  # (batch, num_tags)

        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)  # (batch, num_tags, 1)
            broadcast_emission = emissions[:, i].unsqueeze(1)  # (batch, 1, num_tags)
            next_score = broadcast_score + self.transitions + broadcast_emission
            next_score = torch.logsumexp(next_score, dim=1)  # (batch, num_tags)

            # Apply mask: keep old score where mask is 0
            score = torch.where(mask[:, i].unsqueeze(1).bool(), next_score, score)

        score = score + self.end_transitions
        return torch.logsumexp(score, dim=1)  # (batch,)

    def _score_sentence(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Score a specific tag sequence."""
        batch, seq_len, _ = emissions.shape

        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_len):
            score += self.transitions[tags[:, i - 1], tags[:, i]] * mask[:, i].float()
            score += emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1) * mask[:, i].float()

        # Gather the last valid position for end transitions
        last_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_idx.unsqueeze(1)).squeeze(1)
        score += self.end_transitions[last_tags]

        return score

    def decode(self, emissions: torch.Tensor, mask: Optional[torch.Tensor] = None) -> List[List[int]]:
        """Viterbi decoding: find the best tag sequence."""
        if mask is None:
            mask = torch.ones(emissions.shape[:2], dtype=torch.bool, device=emissions.device)

        batch, seq_len, num_tags = emissions.shape

        score = self.start_transitions + emissions[:, 0]
        history = []

        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            broadcast_emission = emissions[:, i].unsqueeze(1)
            next_score = broadcast_score + self.transitions + broadcast_emission
            next_score, indices = next_score.max(dim=1)
            score = torch.where(mask[:, i].unsqueeze(1).bool(), next_score, score)
            history.append(indices)

        score += self.end_transitions

        # Backtrack
        best_tags_list = []
        _, best_last_tag = score.max(dim=1)

        for b in range(batch):
            best_tags = [best_last_tag[b].item()]
            seq_length = mask[b].long().sum().item()
            for hist in reversed(history[: seq_length - 1]):
                best_tags.append(hist[b][best_tags[-1]].item())
            best_tags.reverse()
            best_tags_list.append(best_tags)

        return best_tags_list


class BiLSTMCRF(nn.Module):
    """BiLSTM-CRF model for NER.

    Architecture:
    1. Embedding (word + optional character-level)
    2. Bidirectional LSTM for contextual features
    3. Linear projection to tag space
    4. CRF for globally optimal decoding
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 256,
        num_tags: int = 9,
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
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_dim, num_tags)
        self.crf = CRF(num_tags)

    def forward(
        self,
        input_ids: torch.Tensor,
        tags: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[List[List[int]]]]:
        """
        Args:
            input_ids: (batch, seq_len)
            tags: (batch, seq_len) — gold tags for training
            mask: (batch, seq_len)
        Returns:
            loss (if tags provided), decoded tag sequences
        """
        if mask is None:
            mask = (input_ids != 0)

        embedded = self.dropout(self.embedding(input_ids))
        lstm_out, _ = self.lstm(embedded)
        emissions = self.projection(self.dropout(lstm_out))

        loss = None
        if tags is not None:
            loss = self.crf(emissions, tags, mask)

        decoded = self.crf.decode(emissions, mask)
        return loss, decoded

