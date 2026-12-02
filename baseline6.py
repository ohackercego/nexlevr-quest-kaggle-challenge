
import pandas as pd
import numpy as np
import warnings; warnings.filterwarnings("ignore")
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str).tolist()
y = df["model"].values

mod = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
E = mod.encode(X, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
np.save(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\emb_train.npy", E)
print("embeddings:", E.shape, "salvos")

cv = StratifiedKFold(5, shuffle=True, random_state=42)
accs = []
for tr, te in cv.split(E, y):
    clf = LogisticRegression(max_iter=3000, C=5)
    clf.fit(E[tr], y[tr])
    accs.append(balanced_accuracy_score(y[te], clf.predict(E[te])))
print(f"MiniLM + LogReg: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
