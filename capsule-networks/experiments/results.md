# Capsule Network Experiment Results

## How to Reproduce

```bash
cd capsule-networks
python experiments/text_classification.py --dataset ag_news --epochs 10
python experiments/text_classification.py --dataset imdb --epochs 5
```

## Notes

- Results depend on hardware (GPU vs CPU), random seed, and hyperparameters
- The capsule network is compared against LSTM and Transformer baselines in `text-classification/comparison.md`
- Dynamic routing adds computational overhead vs standard CNNs — roughly 2-3x training time
- Capsule networks show particular strength on small datasets where the routing mechanism helps generalize
