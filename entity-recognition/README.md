# Named Entity Recognition for Financial Text

Two NER implementations optimized for financial documents:
1. **BiLSTM-CRF** — classical sequence labeling with conditional random fields
2. **Transformer NER** — fine-tuned BERT/RoBERTa for token classification

## Entity Types

| Entity | Description | Example |
|--------|-------------|---------|
| ORG | Organization names | "Deutsche Bank", "Federal Reserve" |
| MONEY | Monetary amounts | "$1.2 billion", "EUR 500M" |
| DATE | Dates and periods | "Q3 2025", "January 15, 2024" |
| REG | Regulatory references | "BCBS 239", "EU AI Act Article 9" |
| METRIC | Financial metrics | "ROE of 12.5%", "CET1 ratio" |

## Usage

```bash
# BiLSTM-CRF
python bilstm_crf.py --train data/train.json --eval data/test.json

# Transformer NER
python transformer_ner.py --model bert-base-uncased --epochs 5
```
