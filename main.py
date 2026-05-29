"""
  Batch SPE entrypoint — mirrors example_spe_workflow.ipynb.

  Reads every .parquet and .csv from DATA_DIR, computes summary statistics,
  saves a CSV per dataset to OUTPUT_DIR.  
"""
import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_DIR   = Path(os.getenv("DATA_DIR",   "/data"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "/output"))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data_files = sorted(DATA_DIR.glob("**/*.parquet")) + sorted(DATA_DIR.glob("**/*.csv"))
if not data_files:
    print("No data files found in", DATA_DIR)
    sys.exit(1)

datasets = {}
for f in data_files:
    df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
    datasets[f.stem] = df
    print(f"Loaded {f.name}: {df.shape[0]:,} rows × {df.shape[1]} cols")

for name, df in datasets.items():
      print(f"\n── {name} ──")
      print(df.describe().to_string())

      # save summary statistics
      summary_path = OUTPUT_DIR / f"{name}_summary_statistics.csv"
      df.describe().to_csv(summary_path)
      print(f"Saved: {summary_path.name}")

      # save histogram for each numeric column
      numeric_cols = df.select_dtypes(include=[np.number]).columns[:3]
      if len(numeric_cols) > 0:
          fig, axes = plt.subplots(1, len(numeric_cols), figsize=(4 * len(numeric_cols), 4))
          if len(numeric_cols) == 1:
              axes = [axes]
          for ax, col in zip(axes, numeric_cols):
              df[col].hist(ax=ax, bins=20)
              ax.set_title(col)
          plt.suptitle(name)
          plt.tight_layout()
          plot_path = OUTPUT_DIR / f"{name}_histogram.png"
          plt.savefig(plot_path)
          plt.close()
          print(f"Saved: {plot_path.name}")

out_files = list(OUTPUT_DIR.glob("**/*"))
print(f"\nOutput dir contains {len(out_files)} file(s).")
