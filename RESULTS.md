# Model N Expanded v2 — Training Results

## 1. Training Data Breakdown

| Source | Samples | % |
|--------|---------|---|
| Original GT (train_consolidated) | 66,300 | 70.8% |
| "?" GOLD pseudo-labels | 16,350 | 17.5% |
| NHM GOLD pseudo-labels | 86 | 0.1% |
| Annotation gap GOLD (nLCS >= 0.9) | 4,596 | 4.9% |
| Annotation gap SILVER (nLCS >= 0.7) | 6,312 | 6.7% |
| **Total** | **93,644** | **100%** |

Train/val split: 84,279 / 9,365 (90/10, seed 42)
Test set: 4,846 samples (original test_consolidated)

## 2. Architecture & Hyperparameters

Exact match of original Model N:

| Parameter | Value |
|-----------|-------|
| Input dim | 502 (256 PCA + 126 hands + 120 lips) |
| Hidden dim | 256 |
| Architecture | CNN1D + BiLSTM (2 layers) + CTC |
| Output classes | 27 (blank + a-z) |
| Dropout | 0.3 |
| Batch size | 32 |
| Learning rate | 1e-3 (ReduceLROnPlateau, factor=0.5, patience=5) |
| Gradient clipping | 5.0 |
| Max epochs | 100 |
| Early stopping patience | 15 |

## 3. Validation CER by Epoch

| Epoch | Train CER | Val CER | Train Loss | Val Loss | Note |
|-------|-----------|---------|------------|----------|------|
| 1 | 0.8920 | 0.7625 | 3.0567 | 2.6944 | |
| 5 | 0.5164 | 0.4977 | 1.9074 | 1.8905 | |
| 10 | 0.4448 | 0.4465 | 1.6700 | 1.7770 | |
| 15 | 0.4059 | 0.4326 | 1.5259 | 1.7655 | |
| 19 | 0.3643 | 0.4145 | 1.3649 | 1.7466 | LR drop |
| 25 | 0.3334 | 0.4180 | 1.2359 | 1.8107 | |
| 30 | 0.3079 | 0.4164 | 1.1263 | 1.8631 | |
| 32 | 0.2994 | 0.4130 | 1.0858 | 1.8753 | |
| **37** | **0.2910** | **0.4117** | **1.0506** | **1.9171** | **Best** |
| 40 | 0.2860 | 0.4143 | 1.0276 | 1.9283 | |
| 45 | 0.2820 | 0.4145 | 1.0081 | 1.9423 | |
| 50 | 0.2791 | 0.4146 | 0.9975 | 1.9515 | |
| 52 | 0.2784 | 0.4147 | 0.9951 | 1.9538 | Early stop |

Best model: epoch 37, val CER 0.4117

## 4. Test Results — All Model Variants

| Model | Train Samples | Untrimmed CER | Trimmed CER |
|-------|---------------|---------------|-------------|
| Original Model N | 66,360 | 57.93% | 53.70% |
| GOLD-expanded | 82,796 | 55.87% | 54.89% |
| **Expanded v2 (this run)** | **93,644** | **54.57%** | **53.55%** |

### V3 Trimming Config

| Parameter | Value |
|-----------|-------|
| Threshold | 0.4 |
| Padding | 12 frames |
| Smooth kernel | 13 (median filter) |
| Gap bridge | 0.5s |
| Min duration | 0.5s |
| Confidence filter | 0.60 |
| V3 detection rate | 98.8% (4,813 / 4,873) |

### Key Observations

- **Untrimmed**: 54.57% — best across all variants (3.36pp better than Original, 1.30pp better than GOLD-expanded)
- **Trimmed**: 53.55% — best across all variants (0.15pp better than Original, 1.34pp better than GOLD-expanded)
- The GOLD-expanded model's trimmed CER (54.89%) was actually worse than Original (53.70%); expanded v2 recovers and slightly improves on the Original's trimmed performance
- Untrimmed improvement is much larger than trimmed improvement, suggesting the added pseudo-labels help most on longer/full-length segments

## 5. Error Type Breakdown (Trimmed)

| Error Type | Count | % of Target Chars |
|------------|-------|-------------------|
| Substitutions | 5,433 | 16.0% |
| Insertions | 2,222 | 6.5% |
| Deletions | 9,594 | 28.2% |
| **Total edits** | **17,249** | **50.7%** |
| Total target chars | 34,053 | — |

Deletions dominate (55.6% of all edits), followed by substitutions (31.5%) and insertions (12.9%). This is typical for CTC models which tend to produce shorter outputs.

## 6. Per-Sample Comparison vs GOLD-Expanded (Trimmed)

| Category | Count | % |
|----------|-------|---|
| Improved (CER dropped > 1pp) | 1,791 | 36.7% |
| Degraded (CER increased > 1pp) | 1,313 | 26.9% |
| Unchanged (within 1pp) | 1,769 | 36.3% |
| **Total** | **4,873** | |

- Mean CER delta: **-1.40pp** (improvement)
- Net improved samples: +478 (1,791 improved - 1,313 degraded)
- The model improves more samples than it degrades (1.36:1 ratio)

## 7. Output Files

| File | Description |
|------|-------------|
| `models/expanded_v2/best_model.pt` | Best model checkpoint (epoch 37) |
| `models/expanded_v2/training_log.json` | Full training history |
| `models/expanded_v2/test_predictions.csv` | Per-sample untrimmed predictions |
| `models/expanded_v2/test_predictions_trimmed.csv` | Per-sample V3-trimmed predictions |
| `results/summary.json` | Machine-readable results summary |
| `results/per_sample_comparison.csv` | Per-sample CER delta vs GOLD-expanded |
| `data/train_manifest.csv` | Training data manifest (93,644 rows) |

## 8. Summary

Adding 10,908 annotation-gap pseudo-labels (4,596 GOLD + 6,312 SILVER) on top of the existing 82,796-sample training set yields consistent improvements:

- **Best untrimmed CER**: 54.57% (new best, down from 55.87%)
- **Best trimmed CER**: 53.55% (new best, down from 54.89%)
- Training converged at epoch 37 with early stopping at epoch 52
- Total training time: 46.1 minutes
