"""Data loading, leak-free splitting and oversampling."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from .preprocess import clean_tamil

TEXT_COL, LABEL_COL = "content", "labels"


def _read(path: Path, labelled: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["clean"] = df[TEXT_COL].apply(clean_tamil)
    if labelled:
        df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
    return df


def load_splits(data_dir, val_frac=0.1, seed=42):
    """Return (train, val, dev, test) DataFrames.

    - train/val: stratified split of PS_train.csv. val is used for epoch
      selection and threshold calibration.
    - dev: the official PS_dev.csv. It is never used for training or tuning,
      so the score on it is the honest held-out number.
    - test: PS_test_without_labels.csv (unlabelled, for the prediction file).
    - test_lab: official labelled test set, if present (final reported score).
    """
    data_dir = Path(data_dir)
    full_train = _read(data_dir / "PS_train.csv", labelled=True)
    full_train = full_train[full_train["clean"].str.len() > 0].reset_index(drop=True)
    dev = _read(data_dir / "PS_dev.csv", labelled=True)
    test_path = data_dir / "PS_test_without_labels.csv"
    test = _read(test_path, labelled=False) if test_path.exists() else None
    test_lab = find_labelled_test(data_dir)

    train, val = train_test_split(
        full_train, test_size=val_frac, random_state=seed,
        stratify=full_train[LABEL_COL],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), dev, test, test_lab


def find_labelled_test(data_dir):
    """The organisers released the gold test labels after the shared task.
    Any CSV with 'test' in its name (other than the unlabelled file) that has
    a labels column is used as the official test set."""
    for p in sorted(Path(data_dir).glob("*.csv")):
        n = p.name.lower()
        if "test" in n and "without" not in n:
            df = pd.read_csv(p)
            if LABEL_COL in df.columns and TEXT_COL in df.columns:
                df["clean"] = df[TEXT_COL].apply(clean_tamil)
                df[LABEL_COL] = df[LABEL_COL].astype(str).str.strip()
                return df
    return None


def oversample(df: pd.DataFrame, label_col: str, seed=42) -> pd.DataFrame:
    """Random oversampling of minority classes. Apply to the TRAINING split only."""
    target = df[label_col].value_counts().max()
    parts = [
        g.sample(target, replace=len(g) < target, random_state=seed)
        for _, g in df.groupby(label_col)
    ]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


class TweetDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.enc = tokenizer(list(texts), truncation=True, max_length=max_len)
        self.labels = None if labels is None else np.asarray(labels)

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[i])
        return item
