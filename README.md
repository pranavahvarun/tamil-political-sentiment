# Tamil Political Sentiment Analysis

Seven-class sentiment classification of Tamil political posts from X (Twitter), built by fine-tuning multilingual transformers (mBERT, XLM-RoBERTa, MuRIL, DistilmBERT) with PyTorch and Hugging Face Transformers.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pranavahvarun/tamil-political-sentiment/blob/main/notebooks/train_colab.ipynb)

## Task

Each post gets exactly one of seven labels:

`Negative` · `Neutral` · `None of the above` · `Opinionated` · `Positive` · `Sarcastic` · `Substantiated`

The data comes from the **Political Multiclass Sentiment Analysis of Tamil X Comments** shared task at [DravidianLangTech@NAACL 2026](https://www.codabench.org/competitions/11327/). It has 4,352 training posts, 544 dev posts and 544 test posts; the organisers released the test labels after the task closed. The task is hard for several reasons:
- the classes are imbalanced
- `Opinionated`, `Neutral` and `Positive` overlap in meaning
- many posts are sarcastic
- the text is informal and mixes scripts

The official metric is **macro F1**, so every class counts equally. For reference, the best run on the official rank list scored macro F1 **0.39** on the hidden test set. Our team's run was submitted after the deadline, so it isn't ranked.

## Approach

```
raw post ──► cleaning ──► tokenizer ──► transformer encoder ──► 7-way softmax ──► per-class scaling ──► label
            (URLs, @mentions,                                                       (tuned on validation)
             emoji, symbols removed;
             hashtag words kept)
```

- **Cleaning** (`src/preprocess.py`): removes URLs, @mentions and emoji, keeps hashtag words, keeps Tamil (U+0B80–U+0BFF) and Latin text, and normalises whitespace.
- **Class imbalance**: either class-weighted loss (`--balance weights`) or random oversampling of minority classes (`--balance oversample`), applied to the **training split only**.
- **Loss**: cross-entropy with label smoothing (0.05).
- **Training**: AdamW, linear warm-up and decay, gradient clipping at 1.0, mixed precision (fp16) and gradient accumulation for the large model.
- **Model selection**: the best model is chosen by its **dev** score, never by test.
- **Threshold calibration** (`src/modeling.py`): coordinate-ascent search for one probability multiplier per class to maximise macro F1. This helps the classes that overlap.

### Evaluation protocol (leak-free)

| Split | Used for |
|---|---|
| `PS_train.csv`, 90% | training (oversampled) |
| `PS_train.csv`, 10% | choosing the best epoch and calibrating thresholds |
| `PS_dev.csv` | held-out check; also decides whether calibration is kept |
| official labelled test set | **final reported score**: never trained or tuned on |

> **Note on an earlier version.** Our first Colab version oversampled the merged train and dev data *before* the 80/20 split. Copies of the same posts ended up in both train and test, and the thresholds were tuned on that test split too, which pushed the score up to about 0.74. This repository fixes that: only the training split is oversampled, and the reported score comes from the official test set, which nothing touches during training or tuning.

## Results

<!-- RESULTS:START -->
Scores on the official **dev** and **test** sets. Neither is used for training, epoch selection or threshold tuning (those use a 10% validation split of PS_train). Test uses the calibration choice made on dev.

| Model | Test Macro F1 | Test Accuracy | Dev Macro F1 | Dev Macro F1 (calibrated) | Dev Accuracy | Best epoch |
|---|---|---|---|---|---|---|
| `bert-base-multilingual-cased` | **0.3088** | 0.2923 | 0.2997 | 0.3100 | 0.2941 | 6/6 |

For reference, the best run on the official shared-task rank list scored test macro F1 0.3935.

Best run: `mbert`. See [`results/mbert/`](results/mbert/) for the classification report, confusion matrix and training curve.

![Confusion matrix](results/mbert/confusion_matrix_dev.png)
<!-- RESULTS:END -->

## Quick start

**Colab (recommended, free T4 GPU):** open the notebook with the badge above, choose a GPU runtime and run all cells.

**Local:**

```bash
git clone https://github.com/pranavahvarun/tamil-political-sentiment.git
cd tamil-political-sentiment
pip install -r requirements.txt
# put the three CSVs in data/ (see data/README.md)

python -m src.train --model bert-base-multilingual-cased --name mbert --epochs 6
python -m src.summarize                       # writes the results table into this README
python -m src.predict --model_dir models/mbert --text "வாக்குறுதி எல்லாம் வெறும் பேச்சு தான்"
```

Other backbones: `--model xlm-roberta-base`, `--model google/muril-base-cased`, `--model distilbert-base-multilingual-cased`.

## Repository layout

```
├── notebooks/train_colab.ipynb   end-to-end Colab run
├── src/
│   ├── preprocess.py             Tamil post cleaning
│   ├── data.py                   loading, leak-free splits, oversampling, Dataset
│   ├── modeling.py               smoothed weighted loss, inference, threshold calibration
│   ├── train.py                  training + evaluation CLI
│   ├── predict.py                classify new posts or a CSV
│   └── summarize.py              builds the results table
├── results/<run>/                metrics.json, classification report, confusion matrix, training curve
├── data/README.md                where to get the dataset
└── requirements.txt
```

Each training run writes these to `results/<run>/`: `metrics.json`, `history.csv`, `classification_report_dev.txt`, `confusion_matrix_dev.png`, `training_curve.png` and `test_predictions.csv`. Model weights go to `models/<run>/`, which git ignores.

## Team

Mini project, Department of CSE, SSN College of Engineering (2026), guided by Dr. Nilu R Salim.
Pranavah Varun · Mani Chidambaram · Sudharshan Vijayaraghavan · Mohammed Aatif · Nirmal R

## License

Code: MIT. Dataset: see the shared task's terms on the competition page.
