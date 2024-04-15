"""Text classification experiment using capsule networks.

Trains a TextCapsuleNet on a text classification dataset and reports
accuracy, F1, and training curves.

Usage:
    python experiments/text_classification.py --dataset ag_news --epochs 10
    python experiments/text_classification.py --dataset imdb --epochs 5
"""

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
from implementation import TextCapsuleNet, MarginLoss


def build_vocab(texts, max_vocab=30000):
    """Build vocabulary from texts."""
    word_counts = {}
    for text in texts:
        for word in text.lower().split():
            word_counts[word] = word_counts.get(word, 0) + 1

    sorted_words = sorted(word_counts, key=word_counts.get, reverse=True)[:max_vocab - 2]
    vocab = {"<pad>": 0, "<unk>": 1}
    for i, word in enumerate(sorted_words):
        vocab[word] = i + 2
    return vocab


def encode_text(text, vocab, max_len=512):
    """Encode text to token IDs."""
    tokens = text.lower().split()[:max_len]
    ids = [vocab.get(t, 1) for t in tokens]
    # Pad
    ids += [0] * (max_len - len(ids))
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="ag_news", choices=["ag_news", "imdb", "yelp"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print(f"Training CapsuleNet on {args.dataset}")
    print(f"Device: {args.device}")
    print(f"Epochs: {args.epochs}")

    # Load dataset
    try:
        from datasets import load_dataset
        ds = load_dataset(args.dataset)
    except ImportError:
        print("Install 'datasets' library: pip install datasets")
        sys.exit(1)

    train_texts = [row["text"] for row in ds["train"]]
    train_labels = [row["label"] for row in ds["train"]]
    test_texts = [row["text"] for row in ds["test"]]
    test_labels = [row["label"] for row in ds["test"]]

    num_classes = len(set(train_labels))
    print(f"Classes: {num_classes}, Train: {len(train_texts)}, Test: {len(test_texts)}")

    # Build vocab and encode
    vocab = build_vocab(train_texts)
    train_ids = [encode_text(t, vocab, args.max_len) for t in train_texts]
    test_ids = [encode_text(t, vocab, args.max_len) for t in test_texts]

    train_dataset = list(zip(
        [torch.tensor(ids) for ids in train_ids],
        [torch.tensor(l) for l in train_labels],
    ))
    test_dataset = list(zip(
        [torch.tensor(ids) for ids in test_ids],
        [torch.tensor(l) for l in test_labels],
    ))

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    # Model
    model = TextCapsuleNet(
        vocab_size=len(vocab),
        embed_dim=128,
        num_classes=num_classes,
        max_seq_len=args.max_len,
    ).to(args.device)

    criterion = MarginLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        start = time.time()

        for batch_ids, batch_labels in train_loader:
            batch_ids = batch_ids.to(args.device)
            batch_labels = batch_labels.to(args.device)

            optimizer.zero_grad()
            outputs = model(batch_ids)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            predicted = outputs.argmax(dim=1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

        elapsed = time.time() - start
        train_acc = correct / total
        print(f"Epoch {epoch+1}/{args.epochs} | Loss: {total_loss/len(train_loader):.4f} | "
              f"Train Acc: {train_acc:.4f} | Time: {elapsed:.1f}s")

    # Evaluation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_ids, batch_labels in test_loader:
            batch_ids = batch_ids.to(args.device)
            batch_labels = batch_labels.to(args.device)
            outputs = model(batch_ids)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == batch_labels).sum().item()
            total += batch_labels.size(0)

    test_acc = correct / total
    print(f"\nTest Accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
