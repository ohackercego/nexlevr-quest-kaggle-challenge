
import pandas as pd
sub = pd.read_parquet(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\kernel_out\submission.parquet")
print(sub.shape, sub.columns.tolist())
print(sub.head(3).to_string())
print(sub["model"].value_counts())
log = open(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\kernel_out\name-that-llm-baseline.log", encoding="utf-8", errors="ignore").read()
print()
print("log:", log[-300:])
