#!/usr/bin/env python3
"""
Train Model N on expanded dataset v2:
  Original GT (66,300) + "?" GOLD (16,350) + NHM GOLD (86) +
  Annotation gap GOLD (4,596) + Annotation gap SILVER (6,312) = 93,644

Architecture and hyperparameters EXACT match of original Model N.
Includes V3 detector trimming evaluation.
"""

import gc
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import median_filter
from torch.utils.data import Dataset, DataLoader, random_split

sys.path.insert(0, str(Path('/home/gfe/bsl_project/keypoint_recognition')))
from ctc_model import KeypointCTCModel, LabelEncoder, compute_cer, ctc_greedy_decode

sys.path.insert(0, str(Path('/home/gfe/bsl_project/improved_detection/scripts')))
from frame_features import extract_all_frame_features
from train_models import CNN1D

sys.stdout.reconfigure(line_buffering=True)

# ══════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════

PROJECT = Path('/home/gfe/bsl_project')
ORIG_FEATURES = PROJECT / 'hand_mesh_features' / 'full_training' / 'features'
GOLD_FEATURES = PROJECT / 'hand_mesh_features' / 'expanded_training_n' / 'features' / 'bobsl_gold'
NHM_FEATURES = PROJECT / 'hand_mesh_features' / 'expanded_training_n' / 'features' / 'nhm_gold'
GAP_FEATURES = PROJECT / 'v3_annotation_gap_features' / 'converted_502d'

V3_MODEL_PATH = PROJECT / 'hard_negative_detection' / 'models_v2' / 'variant3_75_25.pt'
LANDMARKS_DIR = PROJECT / 'full_episode_detection' / 'landmarks'
SAMPLE_INDEX_PATH = PROJECT / 'hand_mesh_features' / 'features' / 'test_consolidated' / 'sample_index.json'

# Previous model for comparison
PREV_GOLD_EXPANDED = PROJECT / 'hand_mesh_features' / 'expanded_training_n' / 'models' / 'gold_expanded'

OUT_BASE = PROJECT / 'model_n_expanded_v2'
MODELS_DIR = OUT_BASE / 'models'
RESULTS_DIR = OUT_BASE / 'results'
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
FPS = 25

# ── Hyperparameters (EXACT match of original Model N) ──
INPUT_DIM = 502
HIDDEN_DIM = 256
NUM_CLASSES = 27
DROPOUT = 0.3
BATCH_SIZE = 32
LR = 1e-3
MAX_EPOCHS = 100
PATIENCE = 15
GRAD_CLIP = 5.0

# V3 trimming config
V3_PP = {
    'smooth_kernel': 13,
    'gap_bridge_s': 0.5,
    'min_duration_s': 0.5,
    'conf_filter': 0.60,
}
V3_THRESHOLD = 0.4
V3_PADDING = 12


# ══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════

class GenericDataset(Dataset):
    def __init__(self, samples, encoder):
        self.samples = []
        self.encoder = encoder
        for feats, label, source in samples:
            encoded = encoder.encode(label)
            if len(encoded) > 0 and feats.shape[0] > 0:
                self.samples.append((feats, encoded, label, source))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feats, encoded, label, source = self.samples[idx]
        return (torch.FloatTensor(feats), encoded,
                feats.shape[0], len(encoded), label, source)


def collate_fn(batch):
    feats, labels, input_lens, target_lens, texts, sources = zip(*batch)
    max_feat_len = max(f.shape[0] for f in feats)
    max_label_len = max(l.shape[0] for l in labels)

    padded_feats = torch.zeros(len(feats), max_feat_len, feats[0].shape[1])
    padded_labels = torch.zeros(len(labels), max_label_len, dtype=torch.long)

    for i, (f, l) in enumerate(zip(feats, labels)):
        padded_feats[i, :f.shape[0]] = f
        padded_labels[i, :l.shape[0]] = l

    return (padded_feats, padded_labels,
            torch.tensor(input_lens, dtype=torch.long),
            torch.tensor(target_lens, dtype=torch.long),
            texts, sources)


def load_original_features(split):
    """Load original Model N features (PCA+Hands+Lips=502d)."""
    pca_data = np.load(str(ORIG_FEATURES / f'{split}_vit_pca.npz'), allow_pickle=True)
    hands_data = np.load(str(ORIG_FEATURES / f'mp_hands_{split}.npz'), allow_pickle=True)
    lips_data = np.load(str(ORIG_FEATURES / f'mp_lips_{split}.npz'), allow_pickle=True)

    with open(str(ORIG_FEATURES / f'{split}_labels.json')) as f:
        labels = json.load(f)

    common_keys = set(pca_data.files) & set(hands_data.files) & set(lips_data.files) & set(labels.keys())
    samples = []
    for key in common_keys:
        label = labels[key]
        if len(label) < 2:
            continue
        pca = pca_data[key]
        h = hands_data[key]
        l = lips_data[key]
        min_len = min(pca.shape[0], h.shape[0], l.shape[0])
        combined = np.concatenate([pca[:min_len], h[:min_len], l[:min_len]], axis=1)
        samples.append((combined.astype(np.float32), label, 'original'))
    pca_data.close(); hands_data.close(); lips_data.close()
    return samples


def load_original_features_keyed(split):
    """Load original features as dict keyed by sample ID (for V3 trimming)."""
    pca_data = np.load(str(ORIG_FEATURES / f'{split}_vit_pca.npz'), allow_pickle=True)
    hands_data = np.load(str(ORIG_FEATURES / f'mp_hands_{split}.npz'), allow_pickle=True)
    lips_data = np.load(str(ORIG_FEATURES / f'mp_lips_{split}.npz'), allow_pickle=True)

    with open(str(ORIG_FEATURES / f'{split}_labels.json')) as f:
        labels = json.load(f)

    common_keys = set(pca_data.files) & set(hands_data.files) & set(lips_data.files) & set(labels.keys())
    keyed = {}
    for key in common_keys:
        pca = pca_data[key]
        h = hands_data[key]
        l = lips_data[key]
        min_len = min(pca.shape[0], h.shape[0], l.shape[0])
        combined = np.concatenate([pca[:min_len], h[:min_len], l[:min_len]], axis=1)
        keyed[key] = (combined.astype(np.float32), labels[key])
    pca_data.close(); hands_data.close(); lips_data.close()
    return keyed


def load_npz_pool(pool_dir, source_tag):
    """Load per-sample NPZ files with 502d combined features."""
    samples = []
    for npz_path in sorted(pool_dir.glob('*.npz')):
        try:
            data = np.load(str(npz_path), allow_pickle=True)
            feats = data['features']
            label = str(data['label'])
            if feats.shape[0] > 0 and feats.shape[1] == INPUT_DIM and len(label) >= 2:
                samples.append((feats.astype(np.float32), label, source_tag))
        except Exception:
            continue
    return samples


# ══════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, criterion, optimizer, encoder):
    model.train()
    total_loss, total_cer, n = 0, 0, 0
    for feats, labels, il, tl, texts, sources in loader:
        feats, labels = feats.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        log_probs, ol = model(feats, il)
        loss = criterion(log_probs, labels, ol, tl)
        if torch.isnan(loss) or torch.isinf(loss):
            continue
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        total_loss += loss.item() * len(feats)

        with torch.no_grad():
            preds = ctc_greedy_decode(log_probs, encoder)
            for p, t in zip(preds, texts):
                total_cer += compute_cer(p, t)
                n += 1

    return total_loss / max(n, 1), total_cer / max(n, 1)


@torch.no_grad()
def eval_epoch(model, loader, criterion, encoder):
    model.eval()
    total_loss, total_cer, n = 0, 0, 0
    all_preds = []
    for feats, labels, il, tl, texts, sources in loader:
        feats, labels = feats.to(DEVICE), labels.to(DEVICE)
        log_probs, ol = model(feats, il)
        loss = criterion(log_probs, labels, ol, tl)
        total_loss += loss.item() * len(feats)

        preds = ctc_greedy_decode(log_probs, encoder)
        for i, (pred_text, target_text) in enumerate(zip(preds, texts)):
            cer_i = compute_cer(pred_text, target_text)
            total_cer += cer_i
            n += 1
            all_preds.append({
                'target': target_text,
                'prediction': pred_text,
                'cer': cer_i,
                'source': sources[i],
            })
    return total_loss / max(n, 1), total_cer / max(n, 1), all_preds


def edit_distance(pred, target):
    m, n = len(pred), len(target)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            if pred[i-1] == target[j-1]: dp[i][j] = dp[i-1][j-1]
            else: dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    return dp[m][n]


def edit_ops(pred, target):
    """Count substitutions, insertions, deletions."""
    m, n = len(pred), len(target)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            if pred[i-1] == target[j-1]: dp[i][j] = dp[i-1][j-1]
            else: dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    subs = ins = dels = 0
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and pred[i-1] == target[j-1]:
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1]+1:
            subs += 1; i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j]+1:
            ins += 1; i -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1]+1:
            dels += 1; j -= 1
        else:
            break
    return subs, ins, dels


def train_model(name, train_samples, test_samples, model_dir):
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    encoder = LabelEncoder()

    full_dataset = GenericDataset(train_samples, encoder)
    n_train = int(0.9 * len(full_dataset))
    n_val = len(full_dataset) - n_train
    train_subset, val_subset = random_split(
        full_dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42))

    test_dataset = GenericDataset(test_samples, encoder)

    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=4)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False,
                             collate_fn=collate_fn, num_workers=4)

    src_counts = defaultdict(int)
    for _, _, _, src in full_dataset.samples:
        src_counts[src] += 1
    print(f"  Dataset: {len(full_dataset)} total "
          f"(train={n_train}, val={n_val}, test={len(test_dataset)})")
    for src, cnt in sorted(src_counts.items()):
        print(f"    {src}: {cnt}")

    model = KeypointCTCModel(
        input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
        num_layers=2, num_classes=NUM_CLASSES, dropout=DROPOUT
    ).to(DEVICE)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5)

    best_val_cer = float('inf')
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        t_ep = time.time()
        train_loss, train_cer = train_epoch(model, train_loader, criterion, optimizer, encoder)
        val_loss, val_cer, _ = eval_epoch(model, val_loader, criterion, encoder)
        scheduler.step(val_loss)

        history.append({
            'epoch': epoch, 'train_loss': round(train_loss, 4),
            'train_cer': round(train_cer, 4),
            'val_loss': round(val_loss, 4), 'val_cer': round(val_cer, 4),
        })

        improved = val_cer < best_val_cer
        if improved:
            best_val_cer = val_cer
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'val_cer': val_cer, 'input_dim': INPUT_DIM,
            }, str(model_dir / 'best_model.pt'))
        else:
            epochs_without_improvement += 1

        if epoch % 5 == 0 or improved or epoch == 1:
            print(f"    Epoch {epoch:3d}: train_cer={train_cer:.4f} val_cer={val_cer:.4f}"
                  f" {'*' if improved else ''} ({time.time()-t_ep:.0f}s)")

        if epochs_without_improvement >= PATIENCE:
            print(f"    Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

    # Load best model
    ckpt = torch.load(str(model_dir / 'best_model.pt'), map_location=DEVICE,
                       weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])

    # Test evaluation
    _, test_cer, test_preds = eval_epoch(model, test_loader, criterion, encoder)
    print(f"  Best epoch: {best_epoch}, val CER: {best_val_cer:.4f}, test CER: {test_cer:.4f}")

    # Save predictions
    pred_df = pd.DataFrame(test_preds)
    pred_df.to_csv(str(model_dir / 'test_predictions.csv'), index=False)

    log = {
        'name': name,
        'best_epoch': best_epoch,
        'best_val_cer': round(best_val_cer, 4),
        'test_cer': round(test_cer, 4),
        'train_samples': len(full_dataset),
        'source_breakdown': dict(src_counts),
        'input_dim': INPUT_DIM,
        'history': history,
    }
    with open(str(model_dir / 'training_log.json'), 'w') as f:
        json.dump(log, f, indent=2)

    return test_cer, test_preds, log


# ══════════════════════════════════════════════════════════════════════════
# V3 DETECTOR TRIMMING
# ══════════════════════════════════════════════════════════════════════════

def load_v3_model():
    ckpt = torch.load(str(V3_MODEL_PATH), map_location='cpu', weights_only=False)
    input_dim = ckpt.get('input_dim', 158)
    ws = ckpt.get('window_size', 25)
    model = CNN1D(input_dim=input_dim)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval().to(DEVICE)
    return model, ckpt.get('scaler_mean'), ckpt.get('scaler_scale'), ws, input_dim


def v3_inference(model, landmarks, smean, sscale, ws, input_dim):
    features = extract_all_frame_features(landmarks)
    n = len(features)
    if n < ws:
        return np.zeros(n)
    if features.shape[1] != input_dim:
        if features.shape[1] < input_dim:
            features = np.concatenate([
                features, np.zeros((n, input_dim - features.shape[1]))], axis=1)
        else:
            features = features[:, :input_dim]
    if smean is not None and sscale is not None:
        features = (features - smean) / (sscale + 1e-8)
    windows = np.lib.stride_tricks.sliding_window_view(features, ws, axis=0)
    windows = np.moveaxis(windows, -1, 1)
    windows = np.ascontiguousarray(windows)
    preds = []
    with torch.no_grad():
        for i in range(0, len(windows), 1024):
            batch = torch.FloatTensor(windows[i:i + 1024]).to(DEVICE)
            logits = model(batch)
            preds.extend(torch.sigmoid(logits).cpu().numpy())
    preds = np.array(preds)
    pad_s = ws // 2
    pad_e = n - len(preds) - pad_s
    probs = np.concatenate([np.zeros(pad_s), preds, np.zeros(max(0, pad_e))])
    return probs[:n]


def find_v3_region(probs, threshold=V3_THRESHOLD):
    n = len(probs)
    smoothed = median_filter(probs, size=V3_PP['smooth_kernel'])
    binary = (smoothed >= threshold).astype(int)
    raw_segs = []
    in_seg, start = False, 0
    for i, val in enumerate(binary):
        if val == 1 and not in_seg:
            start = i; in_seg = True
        elif val == 0 and in_seg:
            raw_segs.append((start, i)); in_seg = False
    if in_seg:
        raw_segs.append((start, n))
    gap_f = int(V3_PP['gap_bridge_s'] * FPS)
    if gap_f > 0 and len(raw_segs) > 1:
        merged = [raw_segs[0]]
        for seg in raw_segs[1:]:
            if seg[0] - merged[-1][1] <= gap_f:
                merged[-1] = (merged[-1][0], seg[1])
            else:
                merged.append(seg)
        raw_segs = merged
    min_f = int(V3_PP['min_duration_s'] * FPS)
    valid = []
    for s, e in raw_segs:
        if e - s < min_f:
            continue
        if probs[s:e].mean() < V3_PP['conf_filter']:
            continue
        valid.append((s, e))
    if not valid:
        return None
    return max(valid, key=lambda x: x[1] - x[0])


def compute_v3_regions(sample_index, test_features_keyed):
    print("\n  Loading V3 detector...")
    v3_model, smean, sscale, ws, v3_dim = load_v3_model()
    print(f"  V3 model: input_dim={v3_dim}, window={ws}")
    print(f"  Trimming: threshold={V3_THRESHOLD}, padding={V3_PADDING}, "
          f"smooth_kernel={V3_PP['smooth_kernel']}")

    ep_clips = defaultdict(list)
    for key in test_features_keyed:
        if key in sample_index:
            ep_clips[sample_index[key]['episode_id']].append(key)

    v3_regions = {}
    ep_list = sorted(ep_clips.keys())
    t0 = time.time()

    for ep_idx, ep_id in enumerate(ep_list):
        lm_path = LANDMARKS_DIR / f'{ep_id}_mediapipe.npz'
        if not lm_path.exists():
            for key in ep_clips[ep_id]:
                v3_regions[key] = None
            continue

        lm_data = np.load(str(lm_path))
        landmarks = lm_data['landmarks']
        ep_n = len(landmarks)

        for key in ep_clips[ep_id]:
            info = sample_index[key]
            sf = int(info['start_time'] * FPS)
            clip_len = test_features_keyed[key][0].shape[0]
            ef = min(sf + clip_len, ep_n)
            sf = max(0, min(sf, ep_n - 1))

            if ef <= sf:
                v3_regions[key] = None
                continue

            clip_lm = landmarks[sf:ef]
            probs = v3_inference(v3_model, clip_lm, smean, sscale, ws, v3_dim)
            region = find_v3_region(probs, threshold=V3_THRESHOLD)
            v3_regions[key] = region

        del landmarks, lm_data

        if (ep_idx + 1) % 50 == 0 or ep_idx == len(ep_list) - 1:
            print(f"    {ep_idx + 1}/{len(ep_list)} episodes ({time.time() - t0:.0f}s)")

    del v3_model
    torch.cuda.empty_cache()

    n_detected = sum(1 for v in v3_regions.values() if v is not None)
    print(f"  V3 detection: {n_detected}/{len(v3_regions)} clips "
          f"({n_detected / max(len(v3_regions), 1) * 100:.1f}%)")

    return v3_regions


def trimmed_eval(model_path, test_features_keyed, v3_regions):
    ckpt = torch.load(str(model_path), map_location=DEVICE, weights_only=False)
    model = KeypointCTCModel(
        input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
        num_layers=2, num_classes=NUM_CLASSES, dropout=DROPOUT
    ).to(DEVICE)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    encoder = LabelEncoder()

    trimmed_samples = []
    for key, (feats, label) in test_features_keyed.items():
        region = v3_regions.get(key)
        if region is not None:
            s, e = region
            ns = max(0, s - V3_PADDING)
            ne = min(feats.shape[0], e + V3_PADDING)
            trimmed = feats[ns:ne]
            if trimmed.shape[0] >= 3:
                feats = trimmed
        trimmed_samples.append((feats, label, 'original'))

    dataset = GenericDataset(trimmed_samples, encoder)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                        collate_fn=collate_fn, num_workers=4)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    _, cer, preds = eval_epoch(model, loader, criterion, encoder)

    del model
    torch.cuda.empty_cache()
    return cer, preds


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    print("=" * 70)
    print("MODEL N EXPANDED v2 — TRAINING & EVALUATION")
    print("=" * 70)

    # ── Load all training data ──
    print("\nLoading original training data...")
    orig_train = load_original_features('train')
    print(f"  Original train: {len(orig_train)}")

    print("Loading original test data...")
    orig_test = load_original_features('test')
    print(f"  Original test: {len(orig_test)}")

    print("Loading '?' GOLD features...")
    qmark_gold = load_npz_pool(GOLD_FEATURES, 'qmark_gold')
    print(f"  '?' GOLD: {len(qmark_gold)}")

    print("Loading NHM GOLD features...")
    nhm_gold = load_npz_pool(NHM_FEATURES, 'nhm_gold')
    print(f"  NHM GOLD: {len(nhm_gold)}")

    print("Loading annotation gap features...")
    gap_feats = load_npz_pool(GAP_FEATURES, 'annot_gap')
    print(f"  Annotation gap: {len(gap_feats)}")

    # ── Combine ──
    all_train = orig_train + qmark_gold + nhm_gold + gap_feats
    print(f"\n  TOTAL training samples: {len(all_train)}")

    # ── Train ──
    print("\n" + "=" * 70)
    print("TRAINING: expanded_v2")
    print("=" * 70)

    test_cer, test_preds, train_log = train_model(
        'expanded_v2', all_train, orig_test,
        MODELS_DIR / 'expanded_v2')

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ── V3 trimmed evaluation ──
    print("\n" + "=" * 70)
    print("V3 TRIMMED EVALUATION")
    print("=" * 70)

    print("  Loading test features (keyed)...")
    test_keyed = load_original_features_keyed('test')
    print(f"  Test samples: {len(test_keyed)}")

    with open(str(SAMPLE_INDEX_PATH)) as f:
        sample_index = json.load(f)

    v3_regions = compute_v3_regions(sample_index, test_keyed)

    # Trimmed eval for new model
    trimmed_cer, trimmed_preds = trimmed_eval(
        MODELS_DIR / 'expanded_v2' / 'best_model.pt',
        test_keyed, v3_regions)
    print(f"  expanded_v2 trimmed CER: {trimmed_cer:.4f}")

    # Save trimmed predictions
    pd.DataFrame(trimmed_preds).to_csv(
        str(MODELS_DIR / 'expanded_v2' / 'test_predictions_trimmed.csv'), index=False)

    # Also evaluate previous GOLD-expanded model for comparison
    prev_trimmed_cer, prev_trimmed_preds = None, None
    prev_model_path = PREV_GOLD_EXPANDED / 'best_model.pt'
    if prev_model_path.exists():
        print("  Evaluating previous GOLD-expanded model...")
        prev_trimmed_cer, prev_trimmed_preds = trimmed_eval(
            prev_model_path, test_keyed, v3_regions)
        print(f"  Previous GOLD-expanded trimmed CER: {prev_trimmed_cer:.4f}")

    # ── Error analysis ──
    print("\n" + "=" * 70)
    print("ERROR ANALYSIS")
    print("=" * 70)

    # Error types (on trimmed predictions)
    total_subs, total_ins, total_dels, total_chars = 0, 0, 0, 0
    for p in trimmed_preds:
        s, i, d = edit_ops(p['prediction'], p['target'])
        total_subs += s
        total_ins += i
        total_dels += d
        total_chars += len(p['target'])

    print(f"  Error breakdown (trimmed):")
    print(f"    Substitutions: {total_subs} ({100*total_subs/max(total_chars,1):.1f}%)")
    print(f"    Insertions:    {total_ins} ({100*total_ins/max(total_chars,1):.1f}%)")
    print(f"    Deletions:     {total_dels} ({100*total_dels/max(total_chars,1):.1f}%)")
    print(f"    Total edits:   {total_subs+total_ins+total_dels}")
    print(f"    Total chars:   {total_chars}")

    # Per-sample comparison with previous GOLD-expanded
    if prev_trimmed_preds is not None:
        prev_df = pd.DataFrame(prev_trimmed_preds)
        curr_df = pd.DataFrame(trimmed_preds)

        # Align by target
        comp = pd.DataFrame({
            'target': curr_df['target'],
            'prev_pred': prev_df['prediction'],
            'prev_cer': prev_df['cer'],
            'new_pred': curr_df['prediction'],
            'new_cer': curr_df['cer'],
        })
        comp['delta'] = comp['new_cer'] - comp['prev_cer']

        improved = (comp['delta'] < -0.01).sum()
        degraded = (comp['delta'] > 0.01).sum()
        unchanged = len(comp) - improved - degraded
        mean_delta = comp['delta'].mean()

        print(f"\n  Per-sample comparison (expanded_v2 vs GOLD-expanded, trimmed):")
        print(f"    Improved: {improved}")
        print(f"    Degraded: {degraded}")
        print(f"    Unchanged: {unchanged}")
        print(f"    Mean CER delta: {mean_delta:+.4f}")

        comp.to_csv(str(RESULTS_DIR / 'per_sample_comparison.csv'), index=False)

    # ── Summary ──
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n  {'Model':<30s} | {'Train':>7s} | {'Untrimmed':>10s} | {'Trimmed':>10s}")
    print(f"  {'-'*30}-+-{'-'*7}-+-{'-'*10}-+-{'-'*10}")
    print(f"  {'Original Model N':<30s} | {'66,360':>7s} | {'57.93%':>10s} | {'53.70%':>10s}")
    print(f"  {'GOLD-expanded':<30s} | {'82,796':>7s} | {'55.87%':>10s} | {'54.89%':>10s}")
    print(f"  {'expanded_v2 (this run)':<30s} | {train_log['train_samples']:>7d} | "
          f"{100*test_cer:>9.2f}% | {100*trimmed_cer:>9.2f}%")

    # Save summary
    summary = {
        'model': 'expanded_v2',
        'train_samples': train_log['train_samples'],
        'source_breakdown': train_log['source_breakdown'],
        'best_epoch': train_log['best_epoch'],
        'best_val_cer': train_log['best_val_cer'],
        'test_cer_untrimmed': round(test_cer, 4),
        'test_cer_trimmed': round(trimmed_cer, 4),
        'trimming_config': {
            'threshold': V3_THRESHOLD,
            'padding': V3_PADDING,
            'smooth_kernel': V3_PP['smooth_kernel'],
        },
        'error_breakdown': {
            'substitutions': total_subs,
            'insertions': total_ins,
            'deletions': total_dels,
            'total_chars': total_chars,
        },
    }
    if prev_trimmed_cer is not None:
        summary['prev_gold_expanded_trimmed_cer'] = round(prev_trimmed_cer, 4)
        summary['per_sample'] = {
            'improved': int(improved),
            'degraded': int(degraded),
            'unchanged': int(unchanged),
            'mean_delta': round(float(mean_delta), 4),
        }

    with open(str(RESULTS_DIR / 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    total_time = time.time() - t0
    print(f"\n  Total time: {total_time / 60:.1f} min")


if __name__ == '__main__':
    main()
