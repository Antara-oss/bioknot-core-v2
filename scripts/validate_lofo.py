import json
import numpy as np
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, classification_report

LABEL_MAP = {"0_1": 0, "3_1": 1, "4_1": 2, "5_2": 3}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}

def fit_predict_stack(X_tr, y_tr, X_te):
    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

    # Inner 5-fold OOF for meta_lr (no in-sample leakage)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_rf = np.zeros((len(y_tr), 4))
    oof_mlp = np.zeros((len(y_tr), 4))
    for itr, iva in skf.split(X_tr_s, y_tr):
        oof_rf[iva] = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_tr_s[itr], y_tr[itr]).predict_proba(X_tr_s[iva])
        oof_mlp[iva] = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42).fit(X_tr_s[itr], y_tr[itr]).predict_proba(X_tr_s[iva])

    cw = {0: 1.0, 1: 2.0, 2: 5.0, 3: 5.0}
    meta = LogisticRegression(class_weight=cw, max_iter=1000, C=2.0, random_state=42).fit(np.hstack([oof_rf, oof_mlp]), y_tr)

    rf_full = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_tr_s, y_tr)
    mlp_full = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42).fit(X_tr_s, y_tr)

    te_in = np.hstack([rf_full.predict_proba(X_te_s), mlp_full.predict_proba(X_te_s)])
    return meta.predict(te_in), meta.predict_proba(te_in)

def report_subset(title, y_true, y_pred, probs=None):
    print(f"\n--- {title} (n={len(y_true)}) ---")
    print(f"Overall Accuracy : {accuracy_score(y_true, y_pred):.2%}")
    print(f"True counts      : {dict(Counter(INV_MAP[y] for y in y_true))}")
    print(f"Pred counts      : {dict(Counter(INV_MAP[y] for y in y_pred))}")
    for cls_id in [2, 3]:
        mask = (y_true == cls_id)
        if mask.sum() > 0:
            acc_c = (y_pred[mask] == cls_id).mean()
            avg_p = probs[mask, cls_id].mean() if probs is not None else float("nan")
            print(f"  Class {INV_MAP[cls_id]} Recall : {acc_c:.2%} ({(y_pred[mask]==cls_id).sum()}/{mask.sum()}) | mean P={avg_p:.3f}")

def main():
    data = json.load(open("data/bioknot_rare_expanded_70id.json"))
    X = np.load("data/embeddings_rare_expanded_70id.npy")
    y = np.array([LABEL_MAP[r["topology"]] for r in data])
    src = np.array([r.get("source", "legacy_652") for r in data])

    is_legacy = (src != "UniProt_SP")
    is_uniprot = (src == "UniProt_SP")
    print(f"Loaded N={len(y)} | legacy_652={is_legacy.sum()} | UniProt_SP={is_uniprot.sum()}")

    # TEST 1: Train purely on experimental PDB (legacy_652) -> Test on UniProt KARI (4_1) & UCH/C12 (5_2)
    y_pred_1, prob_1 = fit_predict_stack(X[is_legacy], y[is_legacy], X[is_uniprot])
    report_subset("TEST 1 (PDB -> UniProt KARI/UCH)", y[is_uniprot], y_pred_1, prob_1)

    # TEST 2: Train on 0_1 + 3_1 (legacy) + UniProt 4_1/5_2 ONLY -> Test on experimental PDB 4_1 & 5_2
    tr_mask_2 = (is_legacy & np.isin(y, [0, 1])) | is_uniprot
    te_mask_2 = (is_legacy & np.isin(y, [2, 3]))
    y_pred_2, prob_2 = fit_predict_stack(X[tr_mask_2], y[tr_mask_2], X[te_mask_2])
    report_subset("TEST 2 (UniProt KARI/UCH -> PDB 4_1/5_2)", y[te_mask_2], y_pred_2, prob_2)

    # TEST 3: Quick sanity check on specific benchmark PDBs if present in te_mask_2
    te_indices = np.where(te_mask_2)[0]
    for i, idx in enumerate(te_indices):
        rid = data[idx]["id"]
        if rid in {"2OOL_A", "4WLP_A"}:
            print(f"  [Holdout PDB] {rid} (true {INV_MAP[y[idx]]}) -> pred {INV_MAP[y_pred_2[i]]} (P={prob_2[i, y[idx]]:.3f})")

if __name__ == "__main__":
    main()
