"""
Eksperyment: czy łączenie modeli z różnych baz poprawia ocenę? (wyniki -> dane/laczenie.json)

Uwaga metodologiczna: w zbiorze UCI bazy 3year/4year/5year opisują te same grupy firm w różnych latach obserwacji,
a w danych nie ma identyfikatora firmy. Model uczony na jednej bazie może więc „znać” firmy z testu innej bazy.
Dlatego oprócz wyniku surowego liczymy wynik po usunięciu z treningów firm podobnych do firm testowych
(najbliżsi sąsiedzi po 6 wolnozmiennych wskaźnikach, promień 0,10 w przestrzeni kwantylowej) – to ostrożne oszacowanie.

    python eksperyment_laczenie.py
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.base import clone
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import QuantileTransformer

import core_logic as cl

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
F = cl.FEATURES
SLOW = ["X29", "X2", "X6", "X24", "X34", "X62"]
rng = np.random.default_rng(1)

S, M = {}, {}
for b in cl.HORIZON_KEYS:
    rek, _ = arff.loadarff(str(HERE / "dane" / f"{b}.arff"))
    cols = [n for n in rek.dtype.names if n != "class"]
    X = pd.DataFrame({n.replace("Attr", "X"): rek[n].astype(float) for n in cols})
    X["class"] = [int(k.decode()) for k in rek["class"]]
    X = X.drop_duplicates().reset_index(drop=True)
    y = X.pop("class").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X[F], y, test_size=.2, stratify=y, random_state=42)
    S[b] = dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, Xfull=X[F])
    M[b] = joblib.load(HERE / "modele" / cl.HORIZONS[b]["file"])["pipeline"]

allX = pd.concat([S[b]["Xfull"] for b in S])
med = allX.median()
qt = QuantileTransformer(n_quantiles=1000, output_distribution="uniform").fit(allX.fillna(med))
T = lambda X, cols=SLOW: qt.transform(X[F].fillna(med))[:, [F.index(c) for c in cols]]   # noqa: E731


def boot(y, pa, pb, n=1000):
    y = np.asarray(y)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum():
            d.append(AP(y[i], pa[i]) - AP(y[i], pb[i]))
    return [float(np.percentile(d, q)) for q in (2.5, 50, 97.5)]


res = {"cross_ap": {m: {t: float(AP(S[t]["yte"], M[m].predict_proba(S[t]["Xte"][F])[:, 1])) for t in S} for m in S},
       "ensemble": {}, "overlap_bankrupts": {}}
for tb in S:
    yte, Xte = S[tb]["yte"].values, S[tb]["Xte"]
    nn_te = T(Xte)
    own = M[tb].predict_proba(Xte[F])[:, 1]
    raw = np.mean([M[b].predict_proba(Xte[F])[:, 1] for b in S], axis=0)
    clean, removed = [own], {}
    for ob in S:
        if ob == tb:
            continue
        tr, ytr = S[ob]["Xtr"], S[ob]["ytr"]
        d = NearestNeighbors(n_neighbors=1).fit(nn_te).kneighbors(T(tr))[0][:, 0]
        keep = d >= 0.10
        removed[ob] = float((~keep).mean())
        clean.append(clone(M[ob]).fit(tr[keep][F], ytr[keep]).predict_proba(Xte[F])[:, 1])
    ens_clean = np.mean(clean, axis=0)
    lo, md, hi = boot(yte, ens_clean, own)
    res["ensemble"][tb] = dict(own_ap=float(AP(yte, own)), raw_ap=float(AP(yte, raw)), raw_auc=float(AUC(yte, raw)),
                               clean_ap=float(AP(yte, ens_clean)), clean_auc=float(AUC(yte, ens_clean)),
                               diff_clean=[lo, md, hi], removed_share=removed)
    # bankruci z testu tb: bliski sobowtór wśród bankrutów innej bazy vs własnej bazy (próbki tej samej wielkości)
    te_b = T(Xte[yte == 1])
    for ob in S:
        if ob == tb:
            continue
        o = T(S[ob]["Xtr"][S[ob]["ytr"] == 1]); w = T(S[tb]["Xtr"][S[tb]["ytr"] == 1]); k = min(len(o), len(w))
        d_o = NearestNeighbors(n_neighbors=1).fit(o[rng.choice(len(o), k, replace=False)]).kneighbors(te_b)[0][:, 0]
        d_w = NearestNeighbors(n_neighbors=1).fit(w[rng.choice(len(w), k, replace=False)]).kneighbors(te_b)[0][:, 0]
        res["overlap_bankrupts"][f"{tb}<-{ob}"] = dict(other_base=float((d_o < 0.05).mean()), own_base=float((d_w < 0.05).mean()))
    print(tb, json.dumps(res["ensemble"][tb]))
(HERE / "dane" / "laczenie.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print("Zapisano dane/laczenie.json")
