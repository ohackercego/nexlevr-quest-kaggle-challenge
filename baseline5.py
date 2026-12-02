
import pandas as pd
import numpy as np
import warnings; warnings.filterwarnings("ignore")
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str).tolist()
y = df["model"].values

print("carregando modelo...")
mod = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
E = mod.encode(X, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
print("embeddings:", E.shape)

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=5))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
s = cross_val_score(clf, E, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
print(f"MiniLM + LogReg: {s.mean():.4f} ± {s.std():.4f}")
np.save(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\emb_train.npy", E)
