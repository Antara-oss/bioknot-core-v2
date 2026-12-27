import json, subprocess, urllib.request, urllib.parse
from collections import Counter
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, matthews_corrcoef, f1_score, log_loss, roc_auc_score

LABEL_MAP = {"0_1": 0, "3_1": 1, "4_1": 2, "5_2": 3}

def fetch_uniprot_fasta(query: str, max_items: int = 80):
    params = urllib.parse.urlencode({
        "query": query,
        "format": "json",
        "fields": "accession,sequence",
        "size": max_items,
    })
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    res = json.loads(urllib.request.urlopen(req, timeout=30).read())
    out = []
    for item in res.get("results", []):
        acc = item["primaryAccession"]
        seq = item.get("sequence", {}).get("value", "")
        if 50 <= len(seq) <= 1020:
            out.append((f"UP_{acc}", seq))
    return out

def main():
    print("[1/4] Fetching reviewed Swiss-Prot 4_1 (KARI) and 5_2 (UCH/C12) sequences...")
    q_41 = '(reviewed:true) AND (protein_name:"Ketol-acid reductoisomerase" OR gene:ilvC)'
    q_52 = '(reviewed:true) AND (protein_name:"Ubiquitin carboxyl-terminal hydrolase isozyme" OR family:"peptidase C12")'
    s41 = fetch_uniprot_fasta(q_41, max_items=100)
    s52 = fetch_uniprot_fasta(q_52, max_items=100)
    print(f"  -> Retrieved 4_1={len(s41)}, 5_2={len(s52)}")

    # Merge with LEGACY_652
    legacy = json.load(open("data/bioknot_clustered_70id.json"))
    legacy_embs = np.load("data/embeddings_70id_esm2_t12_35M_UR50D.npy")
    emb_cache = {r["sequence"]: legacy_embs[i] for i, r in enumerate(legacy)}

    records = [dict(r, source="legacy_652") for r in legacy]
    seen_seqs = {r["sequence"] for r in legacy}
    for topo, items in [("4_1", s41), ("5_2", s52)]:
        for cid, seq in items:
            if seq not in seen_seqs:
                seen_seqs.add(seq)
                records.append({"id": cid, "topology": topo, "sequence": seq, "source": "UniProt_SP"})

    # Cluster at 70%-ID bidirectional (--cov-mode 0)
    print(f"[2/4] Clustering N={len(records)} at 70%-ID (MMseqs2 --cov-mode 0)...")
    subprocess.run(["mkdir", "-p", "data/mmseqs_rare"], check=True)
    with open("data/mmseqs_rare/in.fasta", "w") as f:
        for r in records:
            f.write(f">{r['id']}|{r['topology']}\n{r['sequence']}\n")

    subprocess.run(
        ["mmseqs", "easy-cluster", "data/mmseqs_rare/in.fasta", "data/mmseqs_rare/clu70",
         "data/mmseqs_rare/tmp", "--min-seq-id", "0.7", "-c", "0.8", "--cov-mode", "0"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True
    )

    by_key = {f"{r['id']}|{r['topology']}": r for r in records}
    rep_keys = {l[1:].strip().split()[0] for l in open("data/mmseqs_rare/clu70_rep_seq.fasta") if l.startswith(">")}
    clustered = [by_key[k] for k in rep_keys if k in by_key]
    counts = Counter(r["topology"] for r in clustered)
    print(f"  -> Clustered dataset N={len(clustered)} | Counts={dict(counts)}")
    with open("data/bioknot_rare_expanded_70id.json", "w") as f:
        json.dump(clustered, f, indent=2)

    # Embed only new sequences
    missing = [r["sequence"] for r in clustered if r["sequence"] not in emb_cache]
    print(f"[3/4] Embedding {len(missing)} new sequences with ESM-2 35M (reusing {len(clustered)-len(missing)} cached)...")
    if missing:
        tok = AutoTokenizer.from_pretrained("facebook/esm2_t12_35M_UR50D")
        mdl = AutoModel.from_pretrained("facebook/esm2_t12_35M_UR50D").eval()
        with torch.no_grad():
            for i, seq in enumerate(missing, 1):
                inp = tok(seq[:1020], return_tensors="pt", truncation=True, max_length=1024)
                emb_cache[seq] = mdl(**inp).last_hidden_state[0, 1:-1].mean(dim=0).numpy()
                if i % 25 == 0 or i == len(missing):
                    print(f"     Embedded {i}/{len(missing)}")

    X = np.vstack([emb_cache[r["sequence"]] for r in clustered]).astype(np.float32)
    y = np.array([LABEL_MAP[r["topology"]] for r in clustered])
    y_bin = (y > 0).astype(int)
    np.save("data/embeddings_rare_expanded_70id.npy", X)

    # Strict 5-fold OOF benchmark
    print(f"[4/4] Running strict 5-fold OOF benchmark (N={len(y)})...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_rf, oof_mlp, oof_gate = np.zeros((len(y), 4)), np.zeros((len(y), 4)), np.zeros(len(y))
    for tr, va in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        X_tr, X_va = sc.transform(X[tr]), sc.transform(X[va])
        oof_rf[va] = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(X_tr, y[tr]).predict_proba(X_va)
        oof_mlp[va] = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, early_stopping=True, random_state=42).fit(X_tr, y[tr]).predict_proba(X_va)
        oof_gate[va] = LogisticRegression(class_weight="balanced", max_iter=1000, C=0.5, random_state=42).fit(X_tr, y_bin[tr]).predict_proba(X_va)[:, 1]

    meta_in = np.hstack([oof_rf, oof_mlp])
    cw = {0: 1.0, 1: 2.0, 2: 5.0, 3: 5.0}
    oof_p = np.zeros((len(y), 4))
    for tr, va in skf.split(meta_in, y):
        oof_p[va] = LogisticRegression(class_weight=cw, max_iter=1000, C=2.0, random_state=42).fit(meta_in[tr], y[tr]).predict_proba(meta_in[va])

    preds = oof_p.argmax(axis=1)
    pf1 = f1_score(y, preds, average=None, labels=[0, 1, 2, 3], zero_division=0)
    print("\n=== STRICT OOF: RARE-EXPANDED 70%-ID ===")
    print(f"Binary Gate ROC-AUC : {roc_auc_score(y_bin, oof_gate):.4f}  (vs LEGACY_652: 0.9685)")
    print(f"4-Class Accuracy    : {accuracy_score(y, preds):.2%}  (vs LEGACY_652: 92.33%)")
    print(f"MCC                 : {matthews_corrcoef(y, preds):.4f}  (vs LEGACY_652: 0.8015)")
    print(f"Macro-F1            : {f1_score(y, preds, average='macro', zero_division=0):.4f}  (vs LEGACY_652: 0.8467)")
    print(f"Log-Loss            : {log_loss(y, oof_p):.4f}  (vs LEGACY_652: 0.2560)")
    print(f"Per-class F1        : 0_1={pf1[0]:.3f} | 3_1={pf1[1]:.3f} | 4_1={pf1[2]:.3f} | 5_2={pf1[3]:.3f}")

if __name__ == "__main__":
    main()
