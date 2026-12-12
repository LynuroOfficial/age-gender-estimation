"""Build a comparison table of all training runs (for the thesis results chapter).

    python -m src.compare            # prints a Markdown table and saves runs/comparison.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml


def main(runs_dir: str = "runs"):
    rows = []
    for run in sorted(Path(runs_dir).iterdir()):
        mfile, cfile = run / "metrics.json", run / "config.yaml"
        if not (mfile.exists() and cfile.exists()):
            continue
        m = json.loads(mfile.read_text(encoding="utf-8"))
        c = yaml.safe_load(cfile.read_text(encoding="utf-8"))
        rows.append({
            "run": run.name,
            "backbone": c["model"]["backbone"],
            "img_size": c["model"]["img_size"],
            "params (M)": round(m.get("params", 0) / 1e6, 2),
            "age MAE": m["age_mae"],
            "age RMSE": m["age_rmse"],
            "within 5y": m["age_within_5y"],
            "gender acc": m["gender_accuracy"],
            "train min": m.get("train_minutes"),
        })
    if not rows:
        print("No finished runs found.")
        return
    df = pd.DataFrame(rows).sort_values("age MAE")
    df.to_csv(Path(runs_dir) / "comparison.csv", index=False)
    try:
        print(df.to_markdown(index=False))
    except ImportError:  # 'tabulate' not installed
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
