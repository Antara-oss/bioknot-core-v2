import spaces
import os, torch
import numpy as np
import joblib
import gradio as gr
from transformers import AutoTokenizer, EsmModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "facebook/esm2_t33_650M_UR50D"
CLASSES = ["0_1 (Unknot)", "3_1 (Trefoil)", "4_1 (Fig-8)", "5_2 (Complex)"]

print(f"Loading {MODEL_NAME} on {DEVICE}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
esm = EsmModel.from_pretrained(MODEL_NAME).to(DEVICE).eval()

MODEL_DIR = "models_paper"
scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
rf_path = os.path.join(MODEL_DIR, "rf_base.joblib")
meta_path = os.path.join(MODEL_DIR, "meta_lr.joblib")

missing = [p for p in (scaler_path, rf_path, meta_path) if not os.path.exists(p)]
if missing:
    raise FileNotFoundError(f"Missing required artifacts in {MODEL_DIR}: {missing}")

scaler = joblib.load(scaler_path)
rf_model = joblib.load(rf_path)
meta_model = joblib.load(meta_path)

def embed_sequence(seq: str):
    seq = "".join(c for c in seq.upper() if c.isalpha())[:1022]
    inputs = tokenizer([seq], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(DEVICE)
    with torch.no_grad():
        out = esm(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        mask[:, 0, :] = 0.0
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    return pooled.cpu().numpy().astype(np.float32)

def score_chunk(seq_chunk: str):
    X = embed_sequence(seq_chunk)
    X_scaled = scaler.transform(X)
    p_rf = rf_model.predict_proba(X_scaled)

    # Support both stacked meta-learners (expecting RF probs or [X, p_rf]) and direct classifiers
    n_meta_features = getattr(meta_model, "n_features_in_", None)
    if n_meta_features == p_rf.shape[1]:
        probs = meta_model.predict_proba(p_rf)[0]
    elif n_meta_features == X_scaled.shape[1] + p_rf.shape[1]:
        probs = meta_model.predict_proba(np.hstack([X_scaled, p_rf]))[0]
    else:
        try:
            probs = meta_model.predict_proba(p_rf)[0]
        except Exception:
            probs = p_rf[0]
    return probs

@spaces.GPU
def predict_knot(sequence: str):
    seq = "".join(c for c in sequence.strip().upper() if c.isalpha())
    if len(seq) < 10:
        return {"error": "Sequence too short (minimum 10 amino acids)."}

    if len(seq) <= 400:
        probs = score_chunk(seq)
        return {CLASSES[i]: round(float(probs[i]), 4) for i in range(len(CLASSES))}

    window_size = 400
    stride = 200
    best_probs = None
    best_knot_score = -1.0

    for start in range(0, len(seq), stride):
        end = min(start + window_size, len(seq))
        chunk = seq[start:end]
        if len(chunk) < 50 and best_probs is not None:
            break
        probs = score_chunk(chunk)
        knot_score = float(1.0 - probs[0])
        if knot_score > best_knot_score:
            best_knot_score = knot_score
            best_probs = probs
        if end == len(seq):
            break

    return {CLASSES[i]: round(float(best_probs[i]), 4) for i in range(len(CLASSES))}

demo = gr.Interface(
    fn=predict_knot,
    inputs=gr.Textbox(lines=5, label="Protein Amino Acid Sequence (FASTA body)"),
    outputs=gr.JSON(label="BioKnot-Core v2 Probabilities (N=1,500 | ESM-2 650M)"),
    title="BioKnot-Core v2 — Protein Knot Topology Classifier",
    description="Trained on N=1,500 (1000 Unknot / 320 Trefoil / 110 Fig-8 / 70 Complex) with ESM-2 650M (96.7% Acc, 0.9609 Macro-F1, 0.9348 MCC). Uses sliding-window domain scanning for sequences >400 AA."
)

if __name__ == "__main__":
    demo.launch()
