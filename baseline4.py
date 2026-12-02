
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.sparse import hstack, csr_matrix
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str)
y = df["model"]

# multi-view: word 1-3 case-sensitive + char_wb 2-6 (mais fino que antes):
def views():
    v1 = TfidfVectorizer(ngram_range=(1,3), lowercase=False, min_df=2, sublinear_tf=True, max_features=200000)
    v2 = TfidfVectorizer(analyzer="char_wb", ngram_range=(2,6), min_df=2, sublinear_tf=True, max_features=400000)
    return [csr_matrix(v1.fit_transform(X)), csr_matrix(v2.fit_transform(X))]

Xm = hstack(views()).tocsr()
cv = StratifiedKFold(5, shuffle=True, random_state=42)
s = cross_val_score(LinearSVC(C=0.5, dual="auto"), Xm, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
print(f"multiview 1-3+char2-6 LinearSVC: {s.mean():.4f} ± {s.std():.4f}")
