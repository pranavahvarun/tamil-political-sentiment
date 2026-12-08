"""Collect results/*/metrics.json into results/RESULTS.md and the README results block."""
import json
import re
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def main(results_dir="results", readme="README.md"):
    runs = [json.loads(p.read_text()) for p in Path(results_dir).glob("*/metrics.json")]
    if not runs:
        print("no metrics.json found"); return
    best = lambda r: max(r["dev"]["macro_f1"], r["dev_calibrated"]["macro_f1"])
    runs.sort(key=best, reverse=True)  # ranked by DEV score; test is only reported
    lines = [
        "Scores on the official **dev** and **test** sets. Neither is used for training, epoch selection or threshold tuning "
        "(those use a 10% validation split of PS_train). Test uses the calibration choice made on dev.",
        "",
        "| Run | Model | Imbalance | Test Macro F1 | Test Accuracy | Dev Macro F1 | Dev Macro F1 (calibrated) | Dev Accuracy | Best epoch |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        d, c = r["dev"], r["dev_calibrated"]
        t = r.get("test")
        tf = f"**{t['macro_f1']:.4f}**" if t else "–"
        ta = f"{t['accuracy']:.4f}" if t else "–"
        lines.append(f"| {r['run']} | `{r['model']}` | {r['balance']} | {tf} | {ta} | {d['macro_f1']:.4f} | {c['macro_f1']:.4f} | "
                     f"{d['accuracy']:.4f} | {r['best_epoch']}/{r['epochs']} |")
    top = runs[0]["run"]
    lines += ["", "For reference, the best run on the official shared-task rank list scored test macro F1 0.3935."]
    lines += ["", f"Best run: `{top}`. See [`results/{top}/`](results/{top}/) for the classification report, "
                  "confusion matrix and training curve.", "",
              f"![Confusion matrix](results/{top}/confusion_matrix_dev.png)"]
    block = "\n".join(lines)
    Path(results_dir, "RESULTS.md").write_text("# Results\n\n" + block + "\n")
    rp = Path(readme)
    if rp.exists():
        txt = rp.read_text(encoding="utf-8")
        txt = re.sub(re.escape(START) + ".*?" + re.escape(END), f"{START}\n{block}\n{END}", txt, flags=re.S)
        rp.write_text(txt, encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main()
