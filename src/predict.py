"""Classify new Tamil tweets with a trained model.

  python -m src.predict --model_dir models/bert-base-multilingual-cased --text "..." --text "..."
  python -m src.predict --model_dir models/bert-base-multilingual-cased --csv new.csv --out preds.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .preprocess import clean_tamil


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", required=True)
    p.add_argument("--text", action="append")
    p.add_argument("--csv"); p.add_argument("--column", default="content")
    p.add_argument("--out", default="predictions.csv")
    p.add_argument("--max_len", type=int, default=160)
    a = p.parse_args()

    mdir = Path(a.model_dir)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir).eval()
    id2label = model.config.id2label
    classes = [id2label[i] for i in range(len(id2label))]
    sf = mdir / "class_scales.json"
    scales = np.array([json.loads(sf.read_text())[c] for c in classes]) if sf.exists() else np.ones(len(classes))

    df = pd.read_csv(a.csv) if a.csv else pd.DataFrame({a.column: a.text or []})
    texts = df[a.column].apply(clean_tamil).tolist()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], truncation=True, max_length=a.max_len, padding=True, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, -1).numpy())
    probs = np.vstack(probs)
    df["predicted_label"] = [classes[i] for i in np.argmax(probs * scales, 1)]
    df["confidence"] = probs.max(1).round(3)
    if a.csv:
        df.to_csv(a.out, index=False); print(f"saved {a.out}")
    else:
        print(df[[a.column, "predicted_label", "confidence"]].to_string(index=False))


if __name__ == "__main__":
    main()
