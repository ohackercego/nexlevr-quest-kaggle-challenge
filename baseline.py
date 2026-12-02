
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str)
y = df["model"]

# multi-view TF-IDF (word 1-2 + char 2-5) — o S02 do benchmark público (0.29):
vetores = {
    "word": TfidfVectorizer(ngram_range=(1,2), lowercase=True, min_df=2, sublinear_tf=True),
    "char": TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), min_df=2, sublinear_tf=True),
}
from scipy.sparse import hstack, csr_matrix
views = [csr_matrix(v.fit_transform(X)) for v in vetores.values()]
Xm = hstack(views).tocsr()

clf = RidgeClassifier(alpha=1.0)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = cross_val_score(clf, Xm, y, cv=cv, scoring="balanced_accuracy")
print(f"CV balanced_accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
print(scores.round(4))
