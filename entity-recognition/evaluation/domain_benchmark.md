# Financial NER Benchmark

## Entity Types

| Type | Description | Examples |
|------|-------------|---------|
| ORG | Organizations | Deutsche Bank, Federal Reserve, SEC |
| MONEY | Monetary values | $1.2B, EUR 500 million, 15 basis points |
| DATE | Dates and periods | Q3 2025, FY2024, March 15 |
| REG | Regulatory references | BCBS 239, MiFID II, Dodd-Frank Section 619 |
| METRIC | Financial metrics | ROE 12.5%, CET1 ratio, NPL ratio |

## How to Run

1. Prepare CoNLL-format training data with financial text
2. Train the model:
   ```bash
   python bilstm_crf.py --train data/train.conll --eval data/test.conll
   ```
3. Evaluate with span-level F1:
   ```python
   from evaluation.metrics import span_f1
   results = span_f1(predictions, gold_labels)
   ```

## Notes

- Financial NER requires domain-specific training data
- Pre-trained NER models (spaCy, Stanza) miss domain entities like REG and METRIC
- Fine-tuned transformers significantly outperform BiLSTM-CRF on this task when sufficient training data is available
- BiLSTM-CRF remains competitive on small datasets due to the CRF's structural bias
