# Architecture Comparison

## How to Compare

Run all three models on the same dataset with the same train/test split:

```bash
python models/cnn_text.py --dataset ag_news --epochs 10
python models/bilstm_attention.py --dataset ag_news --epochs 10
python models/transformer_cls.py --model distilbert-base-uncased --epochs 3
```

## Architecture Trade-offs

| Aspect | CNN | BiLSTM + Attention | Transformer |
|--------|-----|-------------------|-------------|
| Training speed | Fast | Medium | Slow |
| Inference speed | Fast | Medium | Medium |
| Parameter count | ~1M | ~3M | ~66M (DistilBERT) |
| Captures long-range | No | Yes | Yes |
| Requires pretraining | No | No | Yes (pretrained weights) |
| GPU required | Optional | Recommended | Recommended |
| Small dataset performance | Good | Good | Requires fine-tuning tricks |
| Large dataset performance | Good | Better | Best |

## Key Observations

1. **CNNs are underrated** for text classification. They're fast, simple, and competitive on many benchmarks. If your text is short (tweets, reviews), CNNs are hard to beat on speed.

2. **Attention is the key differentiator** for BiLSTMs. Without attention, BiLSTMs are worse than CNNs. With attention, they capture which sentences or phrases matter most for classification.

3. **Transformers dominate when pretrained weights are available.** The advantage isn't the architecture — it's the pretraining. Fine-tuning a transformer with 1000 examples often beats training a CNN from scratch with 100,000.

4. **Capsule networks** (see `../capsule-networks/`) offer an interesting middle ground — more expressive than CNNs, faster than transformers, but harder to train and less studied for text.
