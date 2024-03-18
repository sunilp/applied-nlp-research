# Capsule Networks for Text Classification

PyTorch implementation of capsule networks adapted for text classification, based on Sabour et al. (2017) "Dynamic Routing Between Capsules" with modifications for NLP.

## Why Capsule Networks?

Capsule networks represent features as vectors (capsules) rather than scalars, capturing both the presence and properties of features. For text, this means a capsule can encode not just "this word is present" but also "this word appears in this position, with this sentiment, in this syntactic role."

The dynamic routing algorithm allows capsules to form part-whole hierarchies without explicit pooling — potentially capturing document structure more faithfully than max-pooling in CNNs.

## Architecture

```
Input Text → Embedding → Conv1D → Primary Capsules → Digit Capsules → Classification
                                       ↑ dynamic routing ↑
```

## Usage

```python
from implementation import TextCapsuleNet

model = TextCapsuleNet(
    vocab_size=30000,
    embed_dim=300,
    num_classes=5,
    num_capsules=8,
    capsule_dim=16,
)
```

## Results

Run experiments to reproduce results:
```bash
python experiments/text_classification.py --dataset ag_news --epochs 10
```
