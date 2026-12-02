
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import normalize
import warnings; warnings.filterwarnings("ignore")

df = pd.read_csv(r"C:\Users\azure\Downloads\nexlevr-quest-kaggle\data\train.csv")
X = df["text"].astype(str).tolist()
y = df["model"].values
modelos = sorted(df["model"].unique())

def treinar_e_validar(ngram=(2,4)):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    accs = []
    for tr, te in cv.split(X, y):
        vet = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, min_df=2, sublinear_tf=True)
        Mtr = normalize(vet.fit_transform([X[i] for i in tr]))
        Mte = normalize(vet.transform([X[i] for i in te]))
        ytr = y[tr]
        perfis = {}
        for m in modelos:
            idx = [j for j, yy in enumerate(ytr) if yy == m]
            if idx:
                perfis[m] = np.asarray(Mtr[idx].mean(axis=0)).ravel()
        pred = []
        for i in range(Mte.shape[0]):
            v = np.asarray(Mte[i].todense()).ravel()
            sims = {m: float(v @ p) for m, p in perfis.items()}
            pred.append(max(sims, key=sims.get))
        accs.append(balanced_accuracy_score(y[te], pred))
    return np.mean(accs)

print(f"centroide-cosseno char 2-4: {treinar_e_validar():.4f}")
print(f"centroide-cosseno char 3-5: {treinar_e_validar((3,5)):.4f}")
