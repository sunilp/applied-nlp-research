# Applied NLP Research

Implementations and experiments from applied NLP research — capsule networks for text, named entity recognition, text classification architectures, and event-driven NLP systems.

This repository documents a research arc from pre-transformer architectures through modern approaches, with a focus on practical applications in financial text processing.

## Projects

### Capsule Networks for Text Classification
PyTorch implementation of capsule networks applied to document classification. Includes comparison against LSTM and Transformer baselines.

### Entity Recognition for Financial Text
BiLSTM-CRF and fine-tuned Transformer models for named entity recognition on financial documents — extracting organization names, monetary values, dates, and regulatory references.

### Text Classification Architectures
Head-to-head comparison of CNN, BiLSTM with attention, and Transformer-based text classification. Each architecture implemented in PyTorch with shared training and evaluation infrastructure.

### Event-Driven NLP
Real-time NLP processing on event streams — architecture patterns for deploying NLP models in event-driven systems.

## Setup

```bash
pip install -r requirements.txt
```

Requires PyTorch >= 2.0 and Python >= 3.10.

### Related Writing

- [From NER Pipelines to LLM Agents](https://sunilprakash.com/writing/ner-to-agents/)
- [Building NLP Pipelines Before Transformers Were Easy](https://sunilprakash.com/writing/nlp-before-transformers/)

## License

Apache 2.0

