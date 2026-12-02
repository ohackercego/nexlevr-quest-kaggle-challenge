
# Name That LLM — baseline (Nexlevr / Juan Mathews)
# Estratégia: estilometria de superfície — TF-IDF char_wb 2-3 + 4-4 +
# word 1-1, LinearSVC one-vs-rest (C=0.5). CV local: 0.157 balanced acc.
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from scipy.sparse import hstack

treino = pd.read_csv("/kaggle/input/competitions/name-that-llm/train.csv")
teste = pd.read_csv("/kaggle/input/competitions/name-that-llm/test.csv")

mats_tr, mats_te = [], []
for kw in [dict(analyzer="char_wb", ngram_range=(2,3)),
           dict(analyzer="char_wb", ngram_range=(4,4)),
           dict(ngram_range=(1,1), lowercase=True)]:
    vet = TfidfVectorizer(min_df=2, sublinear_tf=True, **kw)
    mats_tr.append(vet.fit_transform(treino["text"].astype(str)))
    mats_te.append(vet.transform(teste["text"].astype(str)))

clf = LinearSVC(C=0.5, dual="auto")
clf.fit(hstack(mats_tr).tocsr(), treino["model"].values)
pred = clf.predict(hstack(mats_te).tocsr())

sub = pd.DataFrame({"id": teste["id"], "model": pred})
sub.to_parquet("submission.parquet", index=False)
print(sub["model"].value_counts())
print("OK — submission.parquet gerado")
