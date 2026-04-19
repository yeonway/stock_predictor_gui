# plotter.py
from __future__ import annotations
import os
import matplotlib.pyplot as plt
import pandas as pd

def save_prediction_plot(df: pd.DataFrame, y_col: str, pred_col: str, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure()
    plt.plot(df.index, df[y_col].values, label=y_col)
    plt.plot(df.index, df[pred_col].values, label=pred_col)
    plt.legend()
    plt.title("Actual vs Predicted Next Close")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
