"""Capsule Network for Text Classification.

PyTorch implementation adapted from Sabour et al. (2017).
Key adaptations for text:
- 1D convolutions instead of 2D (sequential input)
- Pretrained word embeddings
- Length-based classification (capsule vector length = class probability)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


def squash(tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Squashing non-linearity: preserves direction, constrains length to [0, 1].

    ||v_j|| = (||s_j||^2 / (1 + ||s_j||^2)) * (s_j / ||s_j||)
    """
    squared_norm = (tensor ** 2).sum(dim=dim, keepdim=True)
    scale = squared_norm / (1 + squared_norm)
    unit = tensor / (torch.sqrt(squared_norm) + 1e-8)
    return scale * unit


class PrimaryCapsuleLayer(nn.Module):
    """Convert CNN features into primary capsules.

    Takes Conv1D output and reshapes it into capsule vectors.
    Each capsule captures a local pattern in the text.
    """

    def __init__(
        self,
        in_channels: int,
        num_capsules: int,
        capsule_dim: int,
        kernel_size: int = 3,
    ):
        super().__init__()
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.conv = nn.Conv1d(
            in_channels,
            num_capsules * capsule_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, in_channels, seq_len)
        Returns:
            (batch, num_positions * num_capsules, capsule_dim)
        """
        out = self.conv(x)  # (batch, num_capsules * capsule_dim, seq_len)
        batch, _, seq_len = out.shape
        out = out.view(batch, self.num_capsules, self.capsule_dim, seq_len)
        out = out.permute(0, 3, 1, 2)  # (batch, seq_len, num_capsules, capsule_dim)
        out = out.contiguous().view(batch, -1, self.capsule_dim)
        return squash(out)


class DigitCapsuleLayer(nn.Module):
    """Higher-level capsules with dynamic routing.

    Each output capsule represents a class. The routing algorithm
    determines how much each primary capsule contributes to each
    class capsule.
    """

    def __init__(
        self,
        num_input_capsules: int,
        input_dim: int,
        num_output_capsules: int,
        output_dim: int,
        num_routing: int = 3,
    ):
        super().__init__()
        self.num_routing = num_routing
        self.num_output_capsules = num_output_capsules
        self.W = nn.Parameter(
            torch.randn(num_output_capsules, num_input_capsules, output_dim, input_dim)
            * 0.01
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, num_input_capsules, input_dim)
        Returns:
            (batch, num_output_capsules, output_dim)
        """
        batch = x.size(0)
        # Prediction vectors: u_hat = W @ u
        x_expanded = x.unsqueeze(1).unsqueeze(-1)  # (batch, 1, num_in, input_dim, 1)
        W_expanded = self.W.unsqueeze(0)  # (1, num_out, num_in, output_dim, input_dim)
        u_hat = torch.matmul(W_expanded, x_expanded).squeeze(-1)
        # (batch, num_out, num_in, output_dim)

        # Dynamic routing
        b = torch.zeros(batch, self.num_output_capsules, u_hat.size(2), 1, device=x.device)

        for i in range(self.num_routing):
            c = F.softmax(b, dim=1)  # coupling coefficients
            s = (c * u_hat).sum(dim=2)  # weighted sum (batch, num_out, output_dim)
            v = squash(s)  # squash

            if i < self.num_routing - 1:
                agreement = (u_hat * v.unsqueeze(2)).sum(dim=-1, keepdim=True)
                b = b + agreement

        return v


class TextCapsuleNet(nn.Module):
    """Complete capsule network for text classification.

    Architecture:
    1. Embedding layer (pretrained or learned)
    2. Conv1D feature extraction
    3. Primary capsule layer
    4. Digit capsule layer (one capsule per class)
    5. Classification by capsule vector length
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 300,
        num_classes: int = 5,
        num_primary_capsules: int = 8,
        primary_capsule_dim: int = 16,
        digit_capsule_dim: int = 16,
        conv_channels: int = 256,
        num_routing: int = 3,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False,
        max_seq_len: int = 512,
    ):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
        if freeze_embeddings:
            self.embedding.weight.requires_grad = False

        self.conv = nn.Conv1d(embed_dim, conv_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(conv_channels)

        self.primary_capsules = PrimaryCapsuleLayer(
            in_channels=conv_channels,
            num_capsules=num_primary_capsules,
            capsule_dim=primary_capsule_dim,
        )

        num_primary_total = max_seq_len * num_primary_capsules

        self.digit_capsules = DigitCapsuleLayer(
            num_input_capsules=num_primary_total,
            input_dim=primary_capsule_dim,
            num_output_capsules=num_classes,
            output_dim=digit_capsule_dim,
            num_routing=num_routing,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len) — token IDs
        Returns:
            (batch, num_classes) — class probabilities (capsule lengths)
        """
        embedded = self.embedding(x)  # (batch, seq_len, embed_dim)
        embedded = embedded.permute(0, 2, 1)  # (batch, embed_dim, seq_len)

        conv_out = F.relu(self.bn(self.conv(embedded)))  # (batch, channels, seq_len)

        primary = self.primary_capsules(conv_out)  # (batch, num_caps, cap_dim)
        digit = self.digit_capsules(primary)  # (batch, num_classes, digit_dim)

        # Class probability = length of each capsule vector
        probs = torch.sqrt((digit ** 2).sum(dim=-1))  # (batch, num_classes)
        return probs


class MarginLoss(nn.Module):
    """Margin loss for capsule networks.

    L_k = T_k * max(0, m+ - ||v_k||)^2 + lambda * (1 - T_k) * max(0, ||v_k|| - m-)^2
    """

    def __init__(self, m_pos: float = 0.9, m_neg: float = 0.1, lam: float = 0.5):
        super().__init__()
        self.m_pos = m_pos
        self.m_neg = m_neg
        self.lam = lam

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: (batch,) — class indices
        one_hot = F.one_hot(targets, num_classes=predictions.size(1)).float()
        pos = one_hot * F.relu(self.m_pos - predictions) ** 2
        neg = (1 - one_hot) * F.relu(predictions - self.m_neg) ** 2
        return (pos + self.lam * neg).sum(dim=-1).mean()

