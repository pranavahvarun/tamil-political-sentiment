"""Fine-tune a transformer for 7-class Tamil political sentiment.

Leak-free protocol:
  PS_train.csv -> 90% train (oversampled) / 10% validation (untouched)
  validation   -> best-epoch selection + per-class threshold calibration
  PS_dev.csv   -> final held-out evaluation (never trained or tuned on)

Example:
  python -m src.train --model bert-base-multilingual-cased --epochs 6
"""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding,
                          get_linear_schedule_with_warmup)

from .data import LABEL_COL, TweetDataset, load_splits, oversample
from .modeling import (WeightedSmoothLoss, apply_scales, calibrate_scales,
                       predict_proba)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="bert-base-multilingual-cased")
    p.add_argument("--name", default=None, help="run name (default: derived from model)")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--models_dir", default="models")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--max_len", type=int, default=160)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--smoothing", type=float, default=0.05)
    p.add_argument("--balance", choices=["oversample", "weights", "none"], default="oversample",
                   help="imbalance handling on the training split")
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true", help="mixed-precision training on GPU")
    p.add_argument("--grad_accum", type=int, default=1)
    p.add_argument("--no_save_model", action="store_true")
    return p.parse_args()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def scores(y, pred):
    return {"macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 4),
            "weighted_f1": round(f1_score(y, pred, average="weighted", zero_division=0), 4),
            "accuracy": round(accuracy_score(y, pred), 4)}


def main():
    a = parse_args()
    set_seed(a.seed)
    name = a.name or a.model.split("/")[-1]
    out = Path(a.results_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{name}] device={device}")

    # ---- data ------------------------------------------------------------
    train, val, dev, test, test_lab = load_splits(a.data_dir, a.val_frac, a.seed)
    le = LabelEncoder().fit(train[LABEL_COL])
    classes = list(le.classes_)
    dev = dev[dev[LABEL_COL].isin(classes)].reset_index(drop=True)
    print(f"train={len(train)} val={len(val)} dev={len(dev)} "
          f"test={0 if test is None else len(test)} classes={classes}")
    print("train distribution:", train[LABEL_COL].value_counts().to_dict())

    fit_df = oversample(train, LABEL_COL, a.seed) if a.balance == "oversample" else train
    y_fit = le.transform(fit_df[LABEL_COL])
    weights = None
    if a.balance == "weights":
        w = compute_class_weight("balanced", classes=np.arange(len(classes)), y=y_fit)
        weights = torch.tensor(w, dtype=torch.float)

    tok = AutoTokenizer.from_pretrained(a.model)
    collate = DataCollatorWithPadding(tok)
    mk = lambda df, lab, shuffle, bs: torch.utils.data.DataLoader(
        TweetDataset(df["clean"], lab, tok, a.max_len), batch_size=bs,
        shuffle=shuffle, collate_fn=collate)
    train_dl = mk(fit_df, y_fit, True, a.batch_size)
    y_val, y_dev = le.transform(val[LABEL_COL]), le.transform(dev[LABEL_COL])
    val_dl = mk(val, y_val, False, 64)
    dev_dl = mk(dev, y_dev, False, 64)

    # ---- model -----------------------------------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model, num_labels=len(classes),
        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)},
    ).to(device)
    loss_fn = WeightedSmoothLoss(len(classes), a.smoothing, weights).to(device)
    opt = AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    use_amp = a.fp16 and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    total = (len(train_dl) // a.grad_accum) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * a.warmup), total)

    # ---- train, select best epoch on validation --------------------------
    history, best_f1, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        run_loss = 0.0
        for step, batch in enumerate(train_dl, 1):
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(**batch).logits
            loss = loss_fn(logits.float(), y)
            scaler.scale(loss / a.grad_accum).backward()
            if step % a.grad_accum == 0 or step == len(train_dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad()
            run_loss += loss.item()
        vp = predict_proba(model, val_dl, device)
        vs = scores(y_val, vp.argmax(1))
        history.append({"epoch": ep, "train_loss": round(run_loss / len(train_dl), 4), **{f"val_{k}": v for k, v in vs.items()}})
        print(history[-1])
        if vs["macro_f1"] > best_f1:
            best_f1 = vs["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    best_epoch = max(history, key=lambda h: h["val_macro_f1"])["epoch"]

    # ---- calibrate on validation, evaluate on official dev ---------------
    val_probs = predict_proba(model, val_dl, device)
    scales, val_cal_f1 = calibrate_scales(val_probs, y_val)
    dev_probs = predict_proba(model, dev_dl, device)
    dev_raw, dev_cal = dev_probs.argmax(1), apply_scales(dev_probs, scales)

    metrics = {
        "model": a.model, "run": name, "best_epoch": best_epoch, "epochs": a.epochs,
        "balance": a.balance, "lr": a.lr, "batch_size": a.batch_size * a.grad_accum, "fp16": use_amp, "max_len": a.max_len, "seed": a.seed,
        "val_macro_f1": best_f1, "val_macro_f1_calibrated": round(val_cal_f1, 4),
        "dev": scores(y_dev, dev_raw), "dev_calibrated": scores(y_dev, dev_cal),
        "class_scales": {c: round(float(s), 2) for c, s in zip(classes, scales)},
        "train_minutes": round((time.time() - t0) / 60, 1),
    }
    use_cal = metrics["dev_calibrated"]["macro_f1"] >= metrics["dev"]["macro_f1"]
    metrics["use_calibration"] = bool(use_cal)
    if test_lab is not None:
        test_lab = test_lab[test_lab[LABEL_COL].isin(classes)].reset_index(drop=True)
        y_tl = le.transform(test_lab[LABEL_COL])
        tl_probs = predict_proba(model, mk(test_lab, y_tl, False, 64), device)
        tl_pred = apply_scales(tl_probs, scales) if use_cal else tl_probs.argmax(1)
        metrics["test"] = scores(y_tl, tl_pred)
        metrics["test_n"] = int(len(test_lab))
        (out / "classification_report_test.txt").write_text(
            classification_report(y_tl, tl_pred, target_names=classes, digits=4, zero_division=0))
    final_pred = dev_cal if use_cal else dev_raw
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    (out / "classification_report_dev.txt").write_text(
        classification_report(y_dev, final_pred, target_names=classes, digits=4, zero_division=0))
    print(json.dumps(metrics, indent=2))

    # ---- plots -----------------------------------------------------------
    cm = confusion_matrix(y_dev, final_pred, labels=range(len(classes)))
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=40, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{name} on PS_dev (held-out)")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix_dev.png", dpi=140); plt.close(fig)

    h = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(h.epoch, h.val_macro_f1, "o-", label="validation macro F1")
    ax.plot(h.epoch, h.train_loss, "s--", label="train loss")
    ax.set_xlabel("epoch"); ax.legend(); ax.set_title(f"{name} training")
    fig.tight_layout(); fig.savefig(out / "training_curve.png", dpi=140); plt.close(fig)

    # ---- unlabelled test predictions -------------------------------------
    if test is not None:
        test_dl = mk(test, None, False, 64)
        tp = predict_proba(model, test_dl, device)
        tpred = apply_scales(tp, scales) if use_cal else tp.argmax(1)
        test_out = test.drop(columns=["clean"]).copy()
        test_out["predicted_label"] = le.inverse_transform(tpred)
        test_out.to_csv(out / "test_predictions.csv", index=False)

    if not a.no_save_model:
        mdir = Path(a.models_dir) / name
        model.save_pretrained(mdir); tok.save_pretrained(mdir)
        (mdir / "class_scales.json").write_text(json.dumps(metrics["class_scales"], indent=2))
        print(f"model saved to {mdir}")


if __name__ == "__main__":
    main()
