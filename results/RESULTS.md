# Results

Scores on the official **dev** and **test** sets. Neither is used for training, epoch selection or threshold tuning (those use a 10% validation split of PS_train). Test uses the calibration choice made on dev.

| Model | Test Macro F1 | Test Accuracy | Dev Macro F1 | Dev Macro F1 (calibrated) | Dev Accuracy | Best epoch |
|---|---|---|---|---|---|---|
| `bert-base-multilingual-cased` | **0.3088** | 0.2923 | 0.2997 | 0.3100 | 0.2941 | 6/6 |

For reference, the best run on the official shared-task rank list scored test macro F1 0.3935.

Best run: `mbert`. See [`results/mbert/`](results/mbert/) for the classification report, confusion matrix and training curve.

![Confusion matrix](results/mbert/confusion_matrix_dev.png)
