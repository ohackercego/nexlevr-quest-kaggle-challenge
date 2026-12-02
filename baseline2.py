
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from scipy.sparse import hstack, csr_matrix
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str)
y = df["model"]

def avaliar(nome, views_fn, clf_fn):
    Xs = hstack(views_fn()).tocsr()
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    s = cross_val_score(clf_fn(), Xs, y, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
    print(f"{nome}: {s.mean():.4f} ± {s.std():.4f}")
    return s.mean()

# 1) só char_wb 2-5:
avaliar("char 2-5 + Ridge",
    lambda: [csr_matrix(TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), min_df=2, sublinear_tf=True).fit_transform(X))],
    lambda: RidgeClassifier(alpha=1.0))

# 2) char 2-5 + LR multinomial:
avaliar("char 2-5 + LogReg",
    lambda: [csr_matrix(TfidfVectorizer(analyzer="char_wb", ngram_range=(2,5), min_df=2, sublinear_tf=True).fit_transform(X))],
    lambda: LogisticRegression(max_iter=2000, C=10))

# 3) char 3-6 + LR:
avaliar("char 3-6 + LogReg",
    lambda: [csr_matrix(TfidfVectorizer(analyzer="char_wb", ngram_range=(3,6), min_df=2, sublinear_tf=True).fit_transform(X))],
    lambda: LogisticRegression(max_iter=2000, C=10))
