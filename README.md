# spell_dat — BSL Fingerspelling Recogniser

CTC-based recogniser for British Sign Language fingerspelling, trained on BOBSL.

## Model N Expanded v2

Character-level CTC model for decoding fingerspelled letter sequences from detected segments.

- **Architecture:** CTC (Connectionist Temporal Classification)
- **Training data:** BOBSL fingerspelling segments with expanded training set
- **Best standalone CER:** See `RESULTS.md` for detailed metrics
- **Part of three-way ROVER fusion achieving 49.8% CER**

### Files

| Path | Description |
|------|-------------|
| `models/expanded_v2/best_model.pt` | Best checkpoint (14MB) |
| `models/expanded_v2/training_log.json` | Training metrics per epoch |
| `models/expanded_v2/test_predictions.csv` | Full test set predictions |
| `models/expanded_v2/test_predictions_trimmed.csv` | Trimmed predictions |
| `data/train_manifest.csv` | Training manifest (episode IDs, labels) |
| `results/summary.json` | Summary metrics |
| `results/per_sample_comparison.csv` | Per-sample comparison with baselines |
| `train_and_evaluate.py` | Training and evaluation script |
| `RESULTS.md` | Detailed results and analysis |
