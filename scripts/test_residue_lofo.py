import os, json
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

LABEL_MAP = {"0_1": 0, "3_1": 1, "4_1": 2, "5_2": 3}
INV_MAP = {v: k for k, v in LABEL_MAP.items()}
CACHE_PATH = "data/res_embs_rare_703.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_residue_embeddings(data, max_len=1020):
    if os.path.exists(CACHE_PATH):
        print(f"[Cache] Loading per-residue embeddings from {CACHE_PATH}...")
        return torch.load(CACHE_PATH, weights_only=False)

    print(f"[Embed] Extracting per-residue ESM-2 35M embeddings for N={len(data)} (on {DEVICE})...")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
    mdl = AutoModel.from_pretrained("facebook/esm2_t12_35M_UR50D").to(DEVICE).eval()
    embs = []
    with torch.no_grad():
        for i, r in enumerate(data, 1):
            seq = r["sequence"][:max_len]
            inp = tok(seq, return_tensors="pt", truncation=True, max_length=max_len + 2).to(DEVICE)
            h = mdl(**inp).last_hidden_state[0, 1:-1].cpu().half()  # (L, 480) float16
            embs.append(h)
            if i % 100 == 0 or i == len(data):
                print(f"  Embedded {i}/{len(data)}")
    torch.save(embs, CACHE_PATH)
    print(f"[Cache] Saved {CACHE_PATH}")
    return embs

def eval_stats_lr(X_tr, y_tr, X_te, y_te, name):
    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)
    cw = {0: 1.0, 1: 2.0, 2: 5.0, 3: 5.0}
    clf = LogisticRegression(class_weight=cw, max_iter=1000, C=1.0, random_state=42).fit(X_tr_s, y_tr)
    preds = clf.predict(X_te_s)
    probs = clf.predict_proba(X_te_s)
    r41 = (preds[y_te == 2] == 2).mean() if (y_te == 2).any() else float("nan")
    p41 = probs[y_te == 2, 2].mean() if (y_te == 2).any() else float("nan")
    r52 = (preds[y_te == 3] == 3).mean() if (y_te == 3).any() else float("nan")
    p52 = probs[y_te == 3, 3].mean() if (y_te == 3).any() else float("nan")
    print(f"  [{name:18s}] Acc={accuracy_score(y_te, preds):6.2%} | 4_1 Recall={r41:6.2%} (P={p41:.3f}) | 5_2 Recall={r52:6.2%} (P={p52:.3f})")

class SeqDataset(Dataset):
    def __init__(self, embs, labels):
        self.embs = embs
        self.labels = labels
    def __len__(self):
        return len(self.embs)
    def __getitem__(self, idx):
        return self.embs[idx].float(), int(self.labels[idx])

def collate_pad(batch):
    seqs, ys = zip(*batch)
    lens = [s.shape[0] for s in seqs]
    max_l = max(lens)
    D = seqs[0].shape[1]
    padded = torch.zeros(len(seqs), max_l, D)
    mask = torch.zeros(len(seqs), max_l, dtype=torch.bool)
    for i, (s, l) in enumerate(zip(seqs, lens)):
        padded[i, :l] = s
        mask[i, :l] = True
    return padded, mask, torch.tensor(ys, dtype=torch.long)

class KnotCNN1D(nn.Module):
    def __init__(self, d_in=480, d_hid=128, n_classes=4):
        super().__init__()
        self.proj = nn.Linear(d_in, d_hid)
        self.conv5 = nn.Conv1d(d_hid, d_hid, kernel_size=5, padding=2)
        self.conv11 = nn.Conv1d(d_hid, d_hid, kernel_size=11, padding=5)
        self.act = nn.GELU()
        self.attn = nn.Linear(d_hid * 2, 1)
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(d_hid * 4, 64),
            nn.GELU(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x, mask):
        # x: (B, L, D_in)
        h = self.act(self.proj(x)).transpose(1, 2)  # (B, d_hid, L)
        c = torch.cat([self.act(self.conv5(h)), self.act(self.conv11(h))], dim=1).transpose(1, 2)  # (B, L, 2*d_hid)
        # Masked attention pool
        scores = self.attn(c).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        p_attn = (c * w).sum(dim=1)
        # Masked max pool (captures peak local knot-core signal)
        c_masked = c.masked_fill(~mask.unsqueeze(-1), -1e4)
        p_max = c_masked.max(dim=1).values
        return self.head(torch.cat([p_attn, p_max], dim=1))

def eval_cnn(embs, y, tr_idx, te_idx, epochs=18, lr=1e-3):
    torch.manual_seed(42)
    tr_ds = SeqDataset([embs[i] for i in tr_idx], y[tr_idx])
    te_ds = SeqDataset([embs[i] for i in te_idx], y[te_idx])
    tr_ld = DataLoader(tr_ds, batch_size=16, shuffle=True, collate_fn=collate_pad)
    te_ld = DataLoader(te_ds, batch_size=16, shuffle=False, collate_fn=collate_pad)

    model = KnotCNN1D().to(DEVICE)
    cw = torch.tensor([1.0, 2.0, 5.0, 5.0], device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss(weight=cw)

    model.train()
    for _ in range(epochs):
        for xb, mb, yb in tr_ld:
            xb, mb, yb = xb.to(DEVICE), mb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb, mb), yb)
            loss.backward()
            opt.step()

    model.eval()
    all_probs = []
    with torch.no_grad():
        for xb, mb, _ in te_ld:
            xb, mb = xb.to(DEVICE), mb.to(DEVICE)
            all_probs.append(torch.softmax(model(xb, mb), dim=1).cpu().numpy())
    probs = np.vstack(all_probs)
    preds = probs.argmax(axis=1)
    y_te = y[te_idx]
    r41 = (preds[y_te == 2] == 2).mean() if (y_te == 2).any() else float("nan")
    p41 = probs[y_te == 2, 2].mean() if (y_te == 2).any() else float("nan")
    r52 = (preds[y_te == 3] == 3).mean() if (y_te == 3).any() else float("nan")
    p52 = probs[y_te == 3, 3].mean() if (y_te == 3).any() else float("nan")
    print(f"  [{'1D-CNN + Attn+Max':18s}] Acc={accuracy_score(y_te, preds):6.2%} | 4_1 Recall={r41:6.2%} (P={p41:.3f}) | 5_2 Recall={r52:6.2%} (P={p52:.3f})")

def main():
    data = json.load(open("data/bioknot_rare_expanded_70id.json"))
    y = np.array([LABEL_MAP[r["topology"]] for r in data])
    src = np.array([r.get("source", "legacy_652") for r in data])
    is_legacy = (src != "UniProt_SP")
    is_uniprot = (src == "UniProt_SP")

    embs = get_residue_embeddings(data)
    X_mean = np.vstack([e.float().mean(dim=0).numpy() for e in embs])
    X_stats = np.vstack([
        np.concatenate([e.float().mean(0).numpy(), e.float().max(0).values.numpy(), e.float().std(0).numpy()])
        for e in embs
    ])

    splits = [
        ("TEST 1 (PDB -> UniProt KARI/UCH)", np.where(is_legacy)[0], np.where(is_uniprot)[0]),
        ("TEST 2 (UniProt -> PDB 4_1/5_2)", np.where((is_legacy & np.isin(y, [0, 1])) | is_uniprot)[0], np.where(is_legacy & np.isin(y, [2, 3]))[0]),
    ]

    for title, tr_idx, te_idx in splits:
        print(f"\n=== {title} (n_test={len(te_idx)}) ===")
        eval_stats_lr(X_mean[tr_idx], y[tr_idx], X_mean[te_idx], y[te_idx], "Mean-Pool LR")
        eval_stats_lr(X_stats[tr_idx], y[tr_idx], X_stats[te_idx], y[te_idx], "Mean+Max+Std LR")
        eval_cnn(embs, y, tr_idx, te_idx)

if __name__ == "__main__":
    main()
