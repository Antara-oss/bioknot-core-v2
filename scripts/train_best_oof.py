import json, joblib, numpy as np
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, matthews_corrcoef, f1_score, log_loss, roc_auc_score

LABEL_MAP = {"0_1": 0, "3_1": 1, "4_1": 2, "5_2": 3}

def eval_dataset(name, data_path, emb_path, save_out=None):
    data = json.load(open(data_path))
    X = np.load(emb_path)
    y = np.array([LABEL_MAP[r["topology"]] for r in data])
    y_bin = (y > 0).astype(int)
    counts = Counter(y)
    print(f"\n================ {name} (N={len(y)}, counts={dict(counts)}) ================")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_rf = np.zeros((len(y), 4))
    oof_mlp = np.zeros((len(y), 4))
    oof_lr = np.zeros((len(y), 4))
    oof_gate = np.zeros(len(y))

    for tr, va in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        X_tr, X_va = sc.transform(X[tr]), sc.transform(X[va])

        rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_tr, y[tr])
        mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42).fit(X_tr, y[tr])
        lr = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42).fit(X_tr, y[tr])
        gate = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42).fit(X_tr, y_bin[tr])

        oof_rf[va] = rf.predict_proba(X_va)
        oof_mlp[va] = mlp.predict_proba(X_va)
        oof_lr[va] = lr.predict_proba(X_va)
        oof_gate[va] = gate.predict_proba(X_va)[:, 1]

    meta_in = np.hstack([oof_rf, oof_mlp, oof_lr])
    auc = roc_auc_score(y_bin, oof_gate)
    weight_options = {
        "dampened": {0: 1.0, 1: 2.0, 2: 5.0, 3: 5.0},
        "sqrt_bal": {c: float(np.sqrt(len(y) / (4 * counts[c]))) for c in range(4)},
        "balanced": "balanced",
    }

    best = None
    for wname, cw in weight_options.items():
        for C in [0.5, 1.0, 2.0]:
            oof_p = np.zeros((len(y), 4))
            for tr, va in skf.split(meta_in, y):
                m = LogisticRegression(class_weight=cw, max_iter=1000, C=C, random_state=42).fit(meta_in[tr], y[tr])
                oof_p[va] = m.predict_proba(meta_in[va])
            preds = oof_p.argmax(axis=1)
            acc = accuracy_score(y, preds)
            mcc = matthews_corrcoef(y, preds)
            mf1 = f1_score(y, preds, average="macro", zero_division=0)
            ll = log_loss(y, oof_p)
            pf1 = f1_score(y, preds, average=None, labels=[0,1,2,3], zero_division=0)
            score = (mf1, mcc, acc)
            print(f"  [{wname:8s} C={C}] Acc={acc:.2%} MCC={mcc:.4f} MacroF1={mf1:.4f} LL={ll:.4f} | F1={np.round(pf1,3)}")
            if best is None or score > best[0]:
                best = (score, wname, cw, C, acc, mcc, mf1, ll, pf1, auc)

    _, wname, cw, C, acc, mcc, mf1, ll, pf1, auc = best
    print(f"  >>> BEST: {wname} C={C} | Gate AUC={auc:.4f} | Acc={acc:.2%} | MCC={mcc:.4f} | MacroF1={mf1:.4f} | F1={np.round(pf1,3)}")
    return best

eval_dataset("LEGACY_652", "data/bioknot_clustered_70id.json", "data/embeddings_70id_esm2_t12_35M_UR50D.npy")
eval_dataset("NEW_BIDIR_70ID", "data/bioknot_v2_bidir_70id.json", "data/embeddings_v2_bidir_70id.npy")
