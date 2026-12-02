
import pandas as pd
df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
print(df.head(8).to_string()[:1000])
print()
print("tamanhos do texto:", df["text"].str.len().describe())
