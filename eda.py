
import pandas as pd
df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
print(df.shape, df.columns.tolist())
print(df["model"].nunique(), "modelos")
print(df["model"].value_counts().head(20))
print()
print("exemplo de texto:", df.iloc[0, 1][:200] if df.shape[1] > 1 else df.iloc[0, 0][:200])
