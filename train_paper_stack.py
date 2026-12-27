import json
import os
import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, matthews_corrcoef, f1_score

# --- Config ---
DATA_JSON = os.environ.get("DATA_JSON", "data/bioknot_rare_expanded_70id.json")
EMB_NPY = os.environ.get("EMB_NPY", "data/embeddings_rare_expanded_70id.npy")
OUT_DIR = "models_paper"
os.makedirs(OUT_DIR, exist_ok=True)

LABEL_MAP = {"0_1": 0, "3_1": 1, "4_1": 2, "5_2": 3}
NAMES = ["0_1 (Unknot)", "3_1 (Trefoil)", "4_1 (Fig-8)", "5_2 (Complex)"]
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# --- Exact Paper MLP Architecture (Section 2.4) ---
class PaperMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 4):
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

def train_mlp_fold(X_tr, y_tr, X_va, in_dim, epochs=80, batch_size=32, lr=1e-3):
    model = PaperMLP(in_dim=in_dim, num_classes=4)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999), weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    for _ in range(epochs):
        for bx, by in dl:
            if bx.size(0) < 2:
                continue  # BatchNorm1d requires batch >= 2
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X_va, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy()
    return model, probs

# --- Load Dataset ---
with open(DATA_JSON) as f:
    data = json.load(f)
X = np.load(EMB_NPY)
y = np.array([LABEL_MAP[r["topology"]] for r in data])
in_dim = X.shape[1]
print(f"Loaded {len(y)} samples | Embedding dim: {in_dim}")

# --- 5-Fold Stratified OOF Evaluation ---
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof_rf = np.zeros((len(y), 4))
oof_mlp = np.zeros((len(y), 4))

for fold, (tr, va) in enumerate(skf.split(X, y), 1):
    sc = StandardScaler().fit(X[tr])
    X_tr, X_va = sc.transform(X[tr]), sc.transform(X[va])

    # Base Estimator 1: PyTorch MLP (AdamW, BatchNorm, Dropout 0.3)
    _, oof_mlp[va] = train_mlp_fold(X_tr, y[tr], X_va, in_dim=in_dim)

    # Base Estimator 2: Random Forest (500 trees, max_depth=20, max_features=35)
    rf = RandomForestClassifier(
        n_estimators=500,
        criterion="gini",
        max_depth=20,
        max_features=min(35, in_dim),
        random_state=SEED,
        n_jobs=-1,
    )
    rf.fit(X_tr, y[tr])
    oof_rf[va] = rf.predict_proba(X_va)
    print(f"  Fold {fold}/5 complete")

# Meta-Estimator: Multinomial Logistic Regression (C=1.0, L2)
meta_in = np.hstack([oof_rf, oof_mlp])
oof_meta = np.zeros((len(y), 4))
for tr, va in skf.split(meta_in, y):
    meta = LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=SEED)
    meta.fit(meta_in[tr], y[tr])
    oof_meta[va] = meta.predict_proba(meta_in[va])

preds = oof_meta.argmax(axis=1)
gate_auc = roc_auc_score((y > 0).astype(int), 1.0 - oof_meta[:, 0])
mcc = matthews_corrcoef(y, preds)
macro_f1 = f1_score(y, preds, average="macro")

print("\n=== PAPER-SPEC 5-FOLD STRICT OOF RESULTS ===")
print(f"Gate ROC-AUC: {gate_auc:.4f} | MCC: {mcc:.4f} | Macro-F1: {macro_f1:.4f}")
print(classification_report(y, preds, target_names=NAMES, digits=3))
print("Confusion Matrix (rows=True, cols=Pred):")
print(confusion_matrix(y, preds))

# --- Fit Final Models on Full Dataset & Save ---
full_scaler = StandardScaler().fit(X)
X_all = full_scaler.transform(X)

final_mlp, _ = train_mlp_fold(X_all, y, X_all[:2], in_dim=in_dim)
final_rf = RandomForestClassifier(
    n_estimators=500, criterion="gini", max_depth=20,
    max_features=min(35, in_dim), random_state=SEED, n_jobs=-1
).fit(X_all, y)
final_meta = LogisticRegression(C=1.0, penalty="l2", max_iter=1000, random_state=SEED).fit(meta_in, y)

joblib.dump(full_scaler, os.path.join(OUT_DIR, "scaler.joblib"))
joblib.dump(final_rf, os.path.join(OUT_DIR, "rf_base.joblib"))
joblib.dump(final_meta, os.path.join(OUT_DIR, "meta_lr.joblib"))
torch.save({"state_dict": final_mlp.state_dict(), "in_dim": in_dim}, os.path.join(OUT_DIR, "mlp_paper.pt"))
print(f"\nSaved all paper-spec artifacts to {OUT_DIR}/")
