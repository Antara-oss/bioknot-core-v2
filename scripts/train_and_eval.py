import json
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from transformers import AutoTokenizer, EsmModel

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    log_loss,
)

DATA_PATH = Path("data/bioknot_clustered_30id.json")
EVAL_DIR = Path("evals")
MODEL_DIR = Path("models")
EVAL_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

CLASS_NAMES = ["0_1 (Unknot)", "3_1 (Trefoil)", "4_1 (Figure-8)", "5_2 (Complex)"]


def extract_or_load_embeddings(records, model_name, cache_path, max_len=1022):
    if cache_path.exists():
        print(f"[Embeddings] Loading cached embeddings from {cache_path}")
        return np.load(cache_path)

    print(f"[Embeddings] Loading {model_name} on CPU (torch.no_grad)...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = EsmModel.from_pretrained(model_name)
    model.eval()

    embs = []
    with torch.no_grad():
        for idx, rec in enumerate(records):
            seq = rec["sequence"][:max_len]
            inputs = tokenizer(seq, return_tensors="pt", truncation=True, max_length=max_len + 2)
            out = model(**inputs).last_hidden_state.squeeze(0)
            pooled = out[1:-1, :].mean(dim=0).numpy().astype(np.float32)
            embs.append(pooled)
            if (idx + 1) % 50 == 0 or (idx + 1) == len(records):
                print(f"  -> Embedded {idx + 1}/{len(records)} sequences")

    X = np.vstack(embs)
    np.save(cache_path, X)
    print(f"[Embeddings] Saved {X.shape} to {cache_path}")
    return X


class MLPBase(nn.Module):
    def __init__(self, in_dim, num_classes=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_mlp_fold(X_tr, y_tr, X_val, class_weights=None, seed=42, epochs=45, batch_size=32, lr=1e-3):
    torch.manual_seed(seed)
    model = MLPBase(X_tr.shape[1], num_classes=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=class_weights) if class_weights is not None else nn.CrossEntropyLoss()

    ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            if len(bx) < 2:
                continue
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X_val, dtype=torch.float32)), dim=-1).numpy()
    return model, probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="facebook/esm2_t6_8M_UR50D")
    args = parser.parse_args()

    with open(DATA_PATH) as f:
        records = json.load(f)
    y = np.array([r["label"] for r in records], dtype=np.int64)
    y_bin_knot = (y != 0).astype(np.int64)

    tag = args.model.split("/")[-1]
    X = extract_or_load_embeddings(records, args.model, Path(f"data/embeddings_{tag}.npy"))

    # Compute dampened inverse-frequency class weights for MLP
    counts = np.bincount(y, minlength=4).astype(np.float32)
    cw = np.sqrt(counts.sum() / np.maximum(counts, 1.0))
    cw = cw / cw.mean()
    cw_tensor = torch.tensor(cw, dtype=torch.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_mlp = np.zeros((len(y), 4), dtype=np.float64)
    oof_rf = np.zeros((len(y), 4), dtype=np.float64)

    print(f"\n[CV] Stratified 5-Fold CV (balanced) on N={len(y)}, D={X.shape[1]}...")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X[tr_idx])
        X_val_s = scaler.transform(X[val_idx])

        _, mlp_probs = train_mlp_fold(X_tr_s, y[tr_idx], X_val_s, class_weights=cw_tensor, seed=42 + fold)
        oof_mlp[val_idx] = mlp_probs

        rf = RandomForestClassifier(
            n_estimators=500, criterion="gini", max_depth=20,
            max_features=min(35, X.shape[1]), class_weight="balanced",
            random_state=42 + fold, n_jobs=-1
        )
        rf.fit(X[tr_idx], y[tr_idx])
        oof_rf[val_idx] = rf.predict_proba(X[val_idx])
        print(f"  -> Fold {fold}/5 complete")

    X_meta = np.hstack([oof_mlp, oof_rf])
    meta_oof = np.zeros((len(y), 4), dtype=np.float64)
    gate_oof = np.zeros(len(y), dtype=np.float64)

    # 4-class balanced meta-learner + dedicated Binary Early-Exit Gate (0_1 vs Knotted)
    for tr_idx, val_idx in skf.split(X_meta, y_bin_knot):
        meta = LogisticRegression(C=0.5, max_iter=1000)
        meta.fit(X_meta[tr_idx], y[tr_idx])
        meta_oof[val_idx] = meta.predict_proba(X_meta[val_idx])

        gate = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
        gate.fit(X_meta[tr_idx], y_bin_knot[tr_idx])
        gate_oof[val_idx] = gate.predict_proba(X_meta[val_idx])[:, 1]

    y_pred = meta_oof.argmax(axis=1)
    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    y_bin_4 = label_binarize(y, classes=[0, 1, 2, 3])
    roc_macro = roc_auc_score(y_bin_4, meta_oof, average="macro", multi_class="ovr")
    pr_macro = average_precision_score(y_bin_4, meta_oof, average="macro")
    mcc = matthews_corrcoef(y, y_pred)
    ll = log_loss(y, meta_oof)

    # Binary early-exit threshold sweep
    true_knot = (y_bin_knot == 1)
    total_knots = int(true_knot.sum())
    gate_stats = {}
    for thr in [0.10, 0.15, 0.20, 0.25, 0.35, 0.50]:
        skipped = gate_oof < thr
        fn = int((skipped & true_knot).sum())
        gate_stats[f"threshold_{thr:.2f}"] = {
            "knots_missed_fn": fn,
            "total_true_knots": total_knots,
            "fnr_percent": round(100.0 * fn / max(total_knots, 1), 2),
            "total_skipped_percent": round(100.0 * skipped.sum() / len(y), 2),
        }

    eval_summary = {
        "model_backbone": args.model,
        "dataset_size": int(len(y)),
        "binary_gate_roc_auc": round(float(roc_auc_score(y_bin_knot, gate_oof)), 4),
        "binary_gate_pr_auc": round(float(average_precision_score(y_bin_knot, gate_oof)), 4),
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "mcc": round(float(mcc), 4),
        "macro_roc_auc": round(float(roc_macro), 4),
        "macro_pr_auc": round(float(pr_macro), 4),
        "log_loss": round(float(ll), 4),
        "early_exit_gate": gate_stats,
        "confusion_matrix": cm.tolist(),
        "per_class": {k: report[k] for k in CLASS_NAMES},
    }

    with open(EVAL_DIR / "eval_report.json", "w") as f:
        json.dump(eval_summary, f, indent=2)

    # Fit & save final production models
    final_scaler = StandardScaler()
    X_s = final_scaler.fit_transform(X)
    final_mlp, _ = train_mlp_fold(X_s, y, X_s[:2], class_weights=cw_tensor, seed=42)
    final_rf = RandomForestClassifier(
        n_estimators=500, criterion="gini", max_depth=20,
        max_features=min(35, X.shape[1]), class_weight="balanced",
        random_state=42, n_jobs=-1
    ).fit(X, y)
    final_meta = LogisticRegression(C=0.5, max_iter=1000).fit(X_meta, y)
    final_gate = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000).fit(X_meta, y_bin_knot)

    torch.save(final_mlp.state_dict(), MODEL_DIR / "mlp_base.pt")
    joblib.dump(final_rf, MODEL_DIR / "rf_base.joblib")
    joblib.dump(final_meta, MODEL_DIR / "meta_lr.joblib")
    joblib.dump(final_gate, MODEL_DIR / "gate_lr.joblib")
    joblib.dump(final_scaler, MODEL_DIR / "scaler.joblib")

    print("\n=== BALANCED 5-FOLD CV + BINARY EARLY-EXIT GATE ===")
    print(json.dumps({k: v for k, v in eval_summary.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
