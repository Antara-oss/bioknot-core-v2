import json
import joblib
import argparse
import numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, matthews_corrcoef, f1_score, log_loss, roc_auc_score

LABEL_MAP = {"0_1": 0, "3_1": 1, "4_1": 2, "5_2": 3}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/bioknot_clustered_70id.json")
    parser.add_argument("--embs", default="data/embeddings_70id_esm2_t12_35M_UR50D.npy")
    parser.add_argument("--out", default="models_v2_oof")
    args = parser.parse_args()

    data = json.load(open(args.data))
    X = np.load(args.embs)
    y = np.array([LABEL_MAP[r["topology"]] for r in data])
    y_bin = (y > 0).astype(int)

    print(f"Loaded N={len(y)} | X={X.shape} | Class counts={dict(Counter(y))}")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_rf = np.zeros((len(y), 4))
    oof_mlp = np.zeros((len(y), 4))
    oof_gate = np.zeros(len(y))

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        sc = StandardScaler().fit(X[tr])
        X_tr, X_va = sc.transform(X[tr]), sc.transform(X[va])

        rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X_tr, y[tr])
        mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=42).fit(X_tr, y[tr])
        gate = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42).fit(X_tr, y_bin[tr])

        oof_rf[va] = rf.predict_proba(X_va)
        oof_mlp[va] = mlp.predict_proba(X_va)
        oof_gate[va] = gate.predict_proba(X_va)[:, 1]
        print(f"  Fold {fold}/5 complete")

    # Meta-learner CV evaluation strictly on OOF features
    oof_meta_input = np.hstack([oof_rf, oof_mlp])
    oof_meta_probs = np.zeros((len(y), 4))
    cw = {0: 1.0, 1: 2.0, 2: 5.0, 3: 5.0}

    for tr, va in skf.split(oof_meta_input, y):
        meta = LogisticRegression(class_weight=cw, max_iter=1000, C=1.0, random_state=42)
        meta.fit(oof_meta_input[tr], y[tr])
        oof_meta_probs[va] = meta.predict_proba(oof_meta_input[va])

    preds = oof_meta_probs.argmax(axis=1)
    print("\n=== STRICT OOF METRICS (No In-Sample Stacking Leakage) ===")
    print(f"Binary Gate ROC-AUC : {roc_auc_score(y_bin, oof_gate):.4f}")
    print(f"4-Class Accuracy    : {accuracy_score(y, preds):.2%}")
    print(f"MCC                 : {matthews_corrcoef(y, preds):.4f}")
    print(f"Macro-F1            : {f1_score(y, preds, average='macro', zero_division=0):.4f}")
    print(f"Log-Loss            : {log_loss(y, oof_meta_probs):.4f}")
    per_cls = f1_score(y, preds, average=None, labels=[0, 1, 2, 3], zero_division=0)
    print(f"Per-class F1        : 0_1={per_cls[0]:.3f} | 3_1={per_cls[1]:.3f} | 4_1={per_cls[2]:.3f} | 5_2={per_cls[3]:.3f}")

    # Fit final production artifacts on full dataset using OOF meta inputs
    scaler_full = StandardScaler().fit(X)
    X_full = scaler_full.transform(X)
    rf_full = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1).fit(X_full, y)
    mlp_full = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, early_stopping=True, random_state=42).fit(X_full, y)
    gate_full = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42).fit(X_full, y_bin)
    meta_full = LogisticRegression(class_weight=cw, max_iter=1000, C=1.0, random_state=42).fit(oof_meta_input, y)

    joblib.dump(scaler_full, f"{args.out}/scaler.joblib")
    joblib.dump(rf_full, f"{args.out}/rf_base.joblib")
    joblib.dump(mlp_full, f"{args.out}/mlp_sklearn_70id.joblib")
    joblib.dump(gate_full, f"{args.out}/gate_lr.joblib")
    joblib.dump(meta_full, f"{args.out}/meta_lr.joblib")
    print(f"\nSaved clean OOF-stacked artifacts to {args.out}/")

if __name__ == "__main__":
    main()
