"""
Analiza walidacyjna 3 modeli – tworzy pliki pomocnicze używane przez aplikację (folder dane/):

  * dane/kalibracja.json   – dla każdego horyzontu: kalibracja wyniku (skalowanie Platta, jeśli model jest
                             niedokalibrowany), progi (czułość 85% / maks. F1), strefy ryzyka z rzeczywistymi
                             odsetkami bankructw na zbiorze testowym, metryki z przedziałami ufności,
                             tabele czułość/precyzja dla progów, krzywa niezawodności, statystyki braków,
  * dane/referencja.json   – rozkłady 13 wskaźników (zbiory treningowe 3 baz): mediany firm zdrowych i
                             bankrutów, kwantyle do obliczania percentyla,
  * dane/dane_testowe.csv  – zbiory testowe 3 baz (te same podziały co w notatniku).

Zasady (brak „podglądania” testu):
  1. Podział danych identyczny jak w notatniku: deduplikacja po 64 wskaźnikach + klasie, 80/20,
     stratyfikacja, random_state=42. Skrypt SPRAWDZA, że wyniki modeli na teście zgadzają się z zapisanymi.
  2. Kalibrację i progi wyznaczamy WYŁĄCZNIE na predykcjach out-of-fold ze zbioru treningowego
     (5-fold, ten sam estymator co w pliku modelu). Zbiór testowy służy tylko do oceny.

    python analiza_modeli.py
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

import core_logic as cl

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
F = cl.FEATURES
RS = 42
RNG = np.random.default_rng(0)
N_BOOT = 1000
SLOPE_TOL = 0.2          # kalibrujemy, gdy nachylenie kalibracji (OOF) odbiega od 1 o więcej niż tyle
TARGET_RECALL = 0.85     # próg „niskie ryzyko”: powyżej niego mieszczą się ≥85% bankrutów (OOF)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return [float(max(0, c - h)), float(min(1, c + h))]


def load_base(b):
    rek, _ = arff.loadarff(str(HERE / "dane" / f"{b}.arff"))
    cols = [n for n in rek.dtype.names if n != "class"]
    X = pd.DataFrame({n.replace("Attr", "X"): rek[n].astype(float) for n in cols})
    y = pd.Series([int(k.decode("ascii")) for k in rek["class"]], name="class")
    d = X.copy()
    d["class"] = y
    n_raw = len(d)
    d = d.drop_duplicates().reset_index(drop=True)
    y = d.pop("class").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(d[F], y, test_size=0.20, stratify=y, random_state=RS)
    return dict(Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, n_raw=n_raw, Xfull=d[F], yfull=y)


def boot_ci(y, p, fn, n=N_BOOT):
    y = np.asarray(y)
    vals = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q", observed=True).agg(
        y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((d.n * (d.y - d.p).abs()).sum() / d.n.sum())


def main():
    out = {"horizons": {}}
    ref_train, ref_y = [], []
    test_rows = []
    cv = StratifiedKFold(5, shuffle=True, random_state=RS)

    for b in cl.HORIZON_KEYS:
        z = joblib.load(HERE / "modele" / cl.HORIZONS[b]["file"])
        pipe, thr_raw = z["pipeline"], float(z["threshold"])
        D = load_base(b)
        Xtr, Xte, ytr, yte = D["Xtr"], D["Xte"], D["ytr"], D["yte"]

        p_te = pipe.predict_proba(Xte[F])[:, 1]
        ap, auc = average_precision_score(yte, p_te), roc_auc_score(yte, p_te)
        assert abs(ap - z["metryki_test"]["AP (test)"]) < 1e-6, f"{b}: podział danych różni się od notatnika"
        print(f"[{b}] podział zgodny z notatnikiem: AP = {ap:.4f}, ROC-AUC = {auc:.4f}")

        # --- AP w walidacji krzyżowej (to samo kryterium, którym wybierano modele w notatniku)
        ap_folds = cross_validate(clone(pipe), Xtr[F], ytr, cv=cv, scoring="average_precision", n_jobs=1)["test_score"]
        print(f"   AP (CV) = {ap_folds.mean():.4f} ± {ap_folds.std():.4f}")

        # --- predykcje out-of-fold (tylko trening)
        oof = cross_val_predict(clone(pipe), Xtr[F], ytr, cv=cv, method="predict_proba")[:, 1]
        platt = LogisticRegression(C=1e6).fit(logit(oof).reshape(-1, 1), ytr)
        slope, icpt = float(platt.coef_[0][0]), float(platt.intercept_[0])
        use_platt = abs(slope - 1) > SLOPE_TOL
        if use_platt:
            cal = lambda p, s=slope, i=icpt: 1 / (1 + np.exp(-(s * logit(np.asarray(p, float)) + i)))   # noqa: E731
            cal_spec = {"method": "platt", "a": slope, "b": icpt}
        else:
            cal = lambda p: np.asarray(p, float)                                                         # noqa: E731
            cal_spec = {"method": "identity", "a": 1.0, "b": 0.0}
        s_te, s_oof = cal(p_te), cal(oof)

        # --- progi (z OOF): maks. F1 = próg z notatnika (przeliczony kalibracją), czułość 85%
        t_f1 = float(cal(thr_raw))
        t_r85 = float(cal(np.percentile(oof[ytr == 1], (1 - TARGET_RECALL) * 100)))
        t_half = 0.5
        zones_cut = [t_r85, t_f1, t_half]
        assert t_r85 < t_f1 < t_half, f"{b}: nietypowa kolejność progów"

        # --- strefy ryzyka i rzeczywiste odsetki bankructw na TEŚCIE
        names = ["NISKIE", "PODWYŻSZONE", "WYSOKIE", "BARDZO WYSOKIE"]
        edges = [0.0] + zones_cut + [1.0000001]
        zones = []
        for i, nm in enumerate(names):
            m = (s_te >= edges[i]) & (s_te < edges[i + 1])
            m_oof = (s_oof >= edges[i]) & (s_oof < edges[i + 1])
            k, n = int(yte.values[m].sum()), int(m.sum())
            zones.append(dict(name=nm, lo=edges[i], hi=min(edges[i + 1], 1.0), n=n, bankrupt=k,
                              rate=k / n if n else None, ci=wilson(k, n),
                              share_of_firms=n / len(yte), share_of_bankrupts=k / max(1, int(yte.sum())),
                              rate_oof=float(ytr.values[m_oof].mean()) if m_oof.any() else None, n_oof=int(m_oof.sum())))

        # --- punkty pracy (progi) na teście
        def op(t):
            pred = s_te >= t
            tp = int((pred & (yte.values == 1)).sum()); fp = int((pred & (yte.values == 0)).sum())
            fn = int((~pred & (yte.values == 1)).sum()); tn = int((~pred & (yte.values == 0)).sum())
            return dict(threshold=float(t), TP=tp, FP=fp, FN=fn, TN=tn,
                        recall=tp / max(1, tp + fn), precision=tp / max(1, tp + fp),
                        flagged_share=(tp + fp) / len(yte), false_alarm_rate=fp / max(1, fp + tn))
        ops = {"czułość 85% (próg „niskie”)": op(t_r85), "maks. F1 (próg alarmu)": op(t_f1), "50% (próg „bardzo wysokie”)": op(t_half)}

        # --- krzywa niezawodności (test, wynik skalibrowany)
        bins = [0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0000001]
        rel = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (s_te >= lo) & (s_te < hi)
            if m.sum():
                k, n = int(yte.values[m].sum()), int(m.sum())
                rel.append(dict(lo=lo, hi=min(hi, 1.0), n=n, bankrupt=k, observed=k / n, predicted=float(s_te[m].mean()), ci=wilson(k, n)))

        # --- metryki z przedziałami ufności
        metrics = dict(
            ap=ap, ap_ci=boot_ci(yte.values, p_te, average_precision_score),
            auc=auc, auc_ci=boot_ci(yte.values, p_te, roc_auc_score),
            baseline_ap=float(yte.mean()),
            brier_raw=float(brier_score_loss(yte, p_te)), brier_cal=float(brier_score_loss(yte, s_te)),
            logloss_raw=float(log_loss(yte, np.clip(p_te, 1e-4, 1 - 1e-4))), logloss_cal=float(log_loss(yte, np.clip(s_te, 1e-4, 1 - 1e-4))),
            ece_raw=ece(yte.values, p_te), ece_cal=ece(yte.values, s_te),
            ap_oof=float(average_precision_score(ytr, oof)),
            ap_cv=float(ap_folds.mean()), ap_cv_std=float(ap_folds.std()), ap_cv_folds=[float(v) for v in ap_folds],
        )

        # --- braki wskaźników w całej bazie (po deduplikacji)
        full, yfull = D["Xfull"], D["yfull"]
        miss = {f: dict(n_missing=int(full[f].isna().sum()), bankrupt_among_missing=int(yfull[full[f].isna()].sum()),
                        share=float(full[f].isna().mean())) for f in F}

        out["horizons"][b] = dict(
            years=cl.HORIZONS[b]["years"], label=cl.HORIZONS[b]["label"],
            n_raw=D["n_raw"], n_dedup=int(len(full)), n_duplicates=int(D["n_raw"] - len(full)), n_train=int(len(Xtr)), n_test=int(len(Xte)),
            bankrupt_train=int(ytr.sum()), bankrupt_test=int(yte.sum()),
            prevalence_train=float(ytr.mean()), prevalence_test=float(yte.mean()),
            calibration=cal_spec, calibration_slope_oof=slope,
            threshold_raw_f1=thr_raw, thresholds=dict(low=t_r85, alarm=t_f1, very_high=t_half),
            zones=zones, operating_points=ops, reliability=rel, metrics=metrics, missing=miss)
        ref_train.append(Xtr[F])
        ref_y.append(ytr)
        te = Xte[F].copy()
        te.insert(0, "class", yte.values)
        te.insert(0, "baza", b)
        test_rows.append(te)
        print(f"   kalibracja: {cal_spec['method']} (nachylenie OOF {slope:.2f}); progi: niskie<{t_r85:.3f}, alarm≥{t_f1:.3f}; "
              f"Brier {metrics['brier_raw']:.4f}->{metrics['brier_cal']:.4f}, ECE {metrics['ece_raw']:.4f}->{metrics['ece_cal']:.4f}")
        for zn in zones:
            print(f"   {zn['name']:15s} n={zn['n']:5d} bankruci={zn['bankrupt']:3d} odsetek={zn['rate'] if zn['rate'] is None else round(zn['rate'], 3)}")

    # --- referencja: rozkłady wskaźników (zbiory treningowe 3 baz, bez testu)
    R = pd.concat(ref_train, ignore_index=True)
    Y = pd.concat(ref_y, ignore_index=True)
    qs = np.linspace(0, 1, 101)
    ref = dict(n=int(len(R)), n_bankrupt=int(Y.sum()),
               median=R.median().to_dict(), median_healthy=R[Y == 0].median().to_dict(), median_bankrupt=R[Y == 1].median().to_dict(),
               q01=R.quantile(0.01).to_dict(), q99=R.quantile(0.99).to_dict(), missing_share=R.isna().mean().to_dict(),
               quantiles={f: [float(v) for v in R[f].quantile(qs).values] for f in F})
    (HERE / "dane" / "referencja.json").write_text(json.dumps(ref), encoding="utf-8")
    (HERE / "dane" / "kalibracja.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    T = pd.concat(test_rows, ignore_index=True)
    T.insert(0, "id", range(len(T)))
    T.to_csv(HERE / "dane" / "dane_testowe.csv", index=False)
    print("Zapisano: dane/kalibracja.json, dane/referencja.json, dane/dane_testowe.csv", T.shape)


if __name__ == "__main__":
    main()
