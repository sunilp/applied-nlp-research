# Text Classification Architectures

Head-to-head comparison of three architectures for text classification:
1. CNN for text (Kim 2014)
2. BiLSTM with attention
3. Fine-tuned Transformer

All implementations share the same training loop and evaluation infrastructure.

## Usage

```bash
# Train individual models
python models/cnn_text.py --dataset ag_news --epochs 10
python models/bilstm_attention.py --dataset ag_news --epochs 10
python models/transformer_cls.py --model distilbert-base-uncased --epochs 3
```
