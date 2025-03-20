# Event-Driven NLP

Architecture patterns for deploying NLP models in event-driven systems.
Covers real-time text processing on message streams (Kafka, Pub/Sub).

## Key Patterns

1. **Stream Processing** — NLP inference on each message as it arrives
2. **Micro-batching** — buffer messages, process in small batches for GPU efficiency
3. **Fan-out** — run multiple NLP models (NER, classification, sentiment) in parallel
4. **Dead Letter Queue** — handle NLP failures without blocking the stream

## Architecture

```
Source → Message Queue → [NLP Processor] → Results Queue → Consumer
                              ↓
                        [DLQ on failure]
```
