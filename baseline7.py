
import pandas as pd
import numpy as np
import warnings; warnings.filterwarnings("ignore")
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from scipy.sparse import hstack, csr_matrix

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str).tolist()
y = df["model"].values

# ver o peso de CADA view separadamente (char só, word só):
for nome, kwargs in [
    ("char_wb 2-3", dict(analyzer="char_wb", ngram_range=(2,3))),
    ("char_wb 4-5", dict(analyzer="char_wb", ngram_range=(4,5))),
    ("word 1-1 lower", dict(ngram_range=(1,1), lowercase=True)),
    ("word 2-2 lower", dict(ngram_range=(2,2), lowercase=True)),
]:
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    accs = []
    for tr, te in cv.split(X, y):
        vet = TfidfVectorizer(min_df=2, sublinear_tf=True, **kwargs)
        Mtr = vet.fit_transform([X[i] for i in tr])
        Mte = vet.transform([X[i] for i in te])
        clf = LinearSVC(C=1.0, dual="auto")
        clf.fit(Mtr, y[tr])
        accs.append(balanced_accuracy_score(y[te], clf.predict(Mte)))
    print(f"{nome}: {np.mean(accs):.4f}")
