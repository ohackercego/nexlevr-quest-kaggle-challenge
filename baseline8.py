
import pandas as pd
import numpy as np
import warnings; warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from scipy.sparse import hstack

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str).tolist()
y = df["model"].values

cv = StratifiedKFold(5, shuffle=True, random_state=42)

def avaliar(views_kwargs, C):
    accs = []
    for tr, te in cv.split(X, y):
        mats_tr, mats_te = [], []
        for kw in views_kwargs:
            vet = TfidfVectorizer(min_df=2, sublinear_tf=True, **kw)
            mats_tr.append(vet.fit_transform([X[i] for i in tr]))
            mats_te.append(vet.transform([X[i] for i in te]))
        Mtr, Mte = hstack(mats_tr).tocsr(), hstack(mats_te).tocsr()
        clf = LinearSVC(C=C, dual="auto")
        clf.fit(Mtr, y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(Mte)))
    return np.mean(accs), np.std(accs)

views = [dict(analyzer="char_wb", ngram_range=(2,3)),
         dict(analyzer="char_wb", ngram_range=(4,4)),
         dict(ngram_range=(1,1), lowercase=True)]
m, s = avaliar(views, C=0.5)
print(f"3 views + SVC C=0.5: {m:.4f} ± {s:.4f}")
m, s = avaliar(views, C=0.2)
print(f"3 views + SVC C=0.2: {m:.4f} ± {s:.4f}")
m, s = avaliar(views, C=0.1)
print(f"3 views + SVC C=0.1: {m:.4f} ± {s:.4f}")
