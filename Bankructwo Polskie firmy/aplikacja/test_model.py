"""
Testy poprawności: czy modele, kalibracja, strefy ryzyka i funkcje aplikacji liczą to, co powinny.

    python test_model.py
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import core_logic as cl

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'OK ' if ok else 'BŁĄD'}] {name}" + (f"  –  {detail}" if detail else ""))


B = cl.load_all()
ref = cl.load_reference()
kal = json.loads((HERE / "dane" / "kalibracja.json").read_text(encoding="utf-8"))["horizons"]
data = pd.read_csv(HERE / "dane" / "dane_testowe.csv")

# 1. modele, kalibracja, progi ---------------------------------------------------------------------------------
for k, b in B.items():
    check(f"[{k}] 13 wskaźników w dobrej kolejności", b["feature_names"] == cl.FEATURES)
    c = b["cuts"]
    check(f"[{k}] granice stref rosnące (czułość 85% < próg F1 < 50%)", c[0] < c[1] < c[2] == 0.5, f"{[round(x, 3) for x in c]}")
check("Kalibracja: 5year bez zmian, 4year i 3year – skalowanie Platta",
      [B[k]["cal"]["method"] for k in cl.HORIZON_KEYS] == ["identity", "platt", "platt"])

# 2. formuły wskaźników ----------------------------------------------------------------------------------------
d = dict(przychody=10000, koszt_sprzedanych=7000, zysk_sprzedaz=1400, zysk_brutto=1000, zysk_netto=800,
         koszty_oper=8800, koszty_calk=9000, amortyzacja=400, aktywa=8000, aktywa_obr=3500, zapasy=900,
         srodki=700, naleznosci=1600, zob_kr=2300, zob_ogol=3800, zysk_zatrzymany=2500, zysk_brutto_3l=2850)
ind = cl.compute_indicators(d, assets_to_mln=1e-3)
exp = {"X1": 800 / 8000, "X2": 3800 / 8000, "X3": (3500 - 2300) / 8000, "X5": (700 + 1600 - 2300) / (8800 - 400) * 365,
       "X6": 2500 / 8000, "X24": 2850 / 8000, "X29": np.log(8.0), "X34": 8800 / 3800, "X35": 1400 / 8000,
       "X46": (3500 - 900) / 2300, "X56": 0.3, "X58": 0.9, "X62": 2300 * 365 / 10000}
check("Wzory 13 wskaźników zgodne z definicjami UCI", all(np.isclose(ind[f], exp[f]) for f in cl.FEATURES))
check("Zmiana jednostki kwot zmienia tylko X29 (nie ilorazy)",
      all(np.isclose(cl.compute_indicators({k: v * 1000 for k, v in d.items()}, 1e-6)[f], exp[f]) for f in cl.FEATURES))
check("Dzielenie przez zero / brak danych → NaN",
      np.isnan(cl.compute_indicators({**d, "przychody": 0})["X58"]) and np.isnan(cl.compute_indicators({**d, "zob_kr": np.nan})["X46"]))
raw = cl.example_data("Firma pogarszająca się", 5, 2025)
it = cl.indicators_table(raw)
gb = raw.loc["zysk_brutto"].values
check("X24: pierwsze 2 lata NaN, potem suma zysku brutto z 3 lat / aktywa",
      it["X24"].iloc[:2].isna().all() and np.isclose(it["X24"].iloc[4], gb[2:5].sum() / raw.loc["aktywa"].iloc[4]))

# 3. odtworzenie wyników z notatnika na zbiorach testowych WSZYSTKICH trzech baz -------------------------------
for k, b in B.items():
    t = data[data.baza == k]
    p_raw = cl.predict_raw(b, t[cl.FEATURES])
    saved = b["meta"]["metryki_test"]
    check(f"[{k}] AP i ROC-AUC na teście = zapisane w notatniku",
          abs(average_precision_score(t["class"], p_raw) - saved["AP (test)"]) < 1e-6 and abs(roc_auc_score(t["class"], p_raw) - saved["ROC_AUC (test)"]) < 1e-6,
          f"AP {average_precision_score(t['class'], p_raw):.4f}, AUC {roc_auc_score(t['class'], p_raw):.4f}")
    p = cl.predict_proba(b, t[cl.FEATURES])
    check(f"[{k}] kalibracja nie zmienia rankingu (AP bez zmian) i daje wartości w [0, 1]",
          abs(average_precision_score(t["class"], p) - saved["AP (test)"]) < 1e-9 and ((p >= 0) & (p <= 1)).all())
    X_na = t[cl.FEATURES].head(50).copy()
    X_na[["X24", "X5", "X46", "X1"]] = np.nan
    check(f"[{k}] obsługa braków (NaN) bez błędu", np.isfinite(cl.predict_proba(b, X_na)).all())
    m = kal[k]["metrics"]
    check(f"[{k}] kalibracja nie pogarsza błędu kalibracji (ECE) i Briera",
          m["ece_cal"] <= m["ece_raw"] + 0.003 and m["brier_cal"] <= m["brier_raw"] + 1e-4,
          f"ECE {m['ece_raw']:.4f}→{m['ece_cal']:.4f}, Brier {m['brier_raw']:.4f}→{m['brier_cal']:.4f}")
    check(f"[{k}] średnie prognozowane ryzyko ≈ rzeczywista częstość bankructw w teście (±1,5 p.p.)",
          abs(p.mean() - t["class"].mean()) < 0.015, f"{p.mean():.2%} vs {t['class'].mean():.2%}")

# 3b. dane opisowe używane w zakładce „O modelach” zgodne z notatnikiem i plikami modeli ---------------------
nb_ap_cv = {"5year": (0.5704, None), "4year": (0.3828, 0.0403), "3year": (0.3502, 0.0353)}
for k, (apcv, std) in nb_ap_cv.items():
    m = kal[k]["metrics"]
    check(f"[{k}] AP w CV odtworzone z notatnika", abs(m["ap_cv"] - apcv) < 5e-4 and (std is None or abs(m["ap_cv_std"] - std) < 5e-4),
          f"{m['ap_cv']:.4f} ± {m['ap_cv_std']:.4f}")
    est = B[k]["pipeline"].steps[-1][1].get_params()
    check(f"[{k}] model bez wag klas (wynik nie jest sztucznie podbity)", est["class_weight"] is None)
    check(f"[{k}] przedziały ufności obejmują wynik punktowy", kal[k]["metrics"]["ap_ci"][0] <= kal[k]["metrics"]["ap"] <= kal[k]["metrics"]["ap_ci"][1]
          and kal[k]["metrics"]["auc_ci"][0] <= kal[k]["metrics"]["auc"] <= kal[k]["metrics"]["auc_ci"][1])
    check(f"[{k}] liczebności: duplikaty + dedup = rekordy, uczący + test = dedup",
          kal[k]["n_duplicates"] + kal[k]["n_dedup"] == kal[k]["n_raw"] and kal[k]["n_train"] + kal[k]["n_test"] == kal[k]["n_dedup"])
check("Obsługa braków: 4year hybryda, 5year i 3year natywne NaN",
      [B[k]["meta"]["obsluga_brakow"] for k in cl.HORIZON_KEYS] == ["natywne_NaN", "hybryda", "natywne_NaN"])

# 4. strefy ryzyka: monotoniczne odsetki, spójność z JSON ------------------------------------------------------
for k, b in B.items():
    t = data[data.baza == k]
    p = cl.predict_proba(b, t[cl.FEATURES])
    zi = np.array([cl.zone_index(x, b["cuts"]) for x in p])
    rates = [t["class"].values[zi == i].mean() for i in range(4)]
    cnt = [int((zi == i).sum()) for i in range(4)]
    check(f"[{k}] odsetek bankructw rośnie ze strefą ryzyka", all(np.diff(rates) > 0), f"{[round(r, 3) for r in rates]}")
    check(f"[{k}] NISKIE < 3% i BARDZO WYSOKIE > 50% bankructw", rates[0] < 0.03 and rates[3] > 0.5)
    check(f"[{k}] liczebności stref w aplikacji = w kalibracja.json", cnt == [z["n"] for z in kal[k]["zones"]])
    check(f"[{k}] strefa NISKIE zawiera ≤ 25% bankrutów (próg czułości 85% z OOF)",
          kal[k]["zones"][0]["share_of_bankrupts"] <= 0.25, f"{kal[k]['zones'][0]['share_of_bankrupts']:.1%}")
check("Klasy ryzyka względem granic", [cl.risk_label(p, [0.04, 0.2, 0.5])[0] for p in (0.01, 0.1, 0.3, 0.8)] ==
      ["NISKIE", "PODWYŻSZONE", "WYSOKIE", "BARDZO WYSOKIE"])

# 5. sens biznesowy --------------------------------------------------------------------------------------------
bad = cl.indicators_table(cl.example_data("Firma pogarszająca się", 5, 2025)).iloc[[-1]]
good = cl.indicators_table(cl.example_data("Firma zdrowa", 5, 2025)).iloc[[-1]]
for k, b in B.items():
    pb, pg = cl.predict_proba(b, bad)[0], cl.predict_proba(b, good)[0]
    check(f"[{k}] firma w kryzysie: strefa WYSOKIE+; zdrowa: strefa NISKIE", cl.zone_index(pb, b["cuts"]) >= 2 and cl.zone_index(pg, b["cuts"]) == 0,
          f"{pb:.1%} vs {pg:.1%}")
drv = cl.drivers_table(B["5year"], bad.iloc[0], ref)
check("Diagnoza: tabela posortowana, największy czynnik podnosi ryzyko", drv["wplyw_pp"].is_monotonic_decreasing and drv["wplyw_pp"].iloc[0] > 0)
check("Percentyl: mediana ≈ 50, poniżej minimum 0, powyżej maksimum 100",
      abs(cl.percentile_of(ref, "X2", ref["median"]["X2"]) - 50) < 2 and cl.percentile_of(ref, "X2", -1e9) == 0 and cl.percentile_of(ref, "X2", 1e9) == 100)

# 6. korekta prevalence ----------------------------------------------------------------------------------------
p = np.array([0.01, 0.1, 0.5, 0.9])
check("Korekta prevalence: ten sam odsetek = bez zmian; niższy odsetek obniża, wyższy podnosi; ranking zachowany",
      np.allclose(cl.adjust_prior(p, 0.07, 0.07), p) and (cl.adjust_prior(p, 0.07, 0.01) < p).all()
      and (cl.adjust_prior(p, 0.07, 0.2) > p).all() and np.all(np.diff(cl.adjust_prior(p, 0.07, 0.01)) > 0))

# 7. kontrola danych i scenariusze -----------------------------------------------------------------------------
col = str(raw.columns[-1])
last = {k: float(raw.loc[k, col]) for k in cl.RAW_KEYS}
check("Kontrola danych: brak uwag dla poprawnych przykładów", cl.check_raw(last) == [])
check("Kontrola danych: wykrywa aktywa obrotowe > aktywa i zob. kr. > zob. ogółem",
      len([i for i in cl.check_raw({**last, "aktywa_obr": last["aktywa"] * 1.5, "zob_kr": last["zob_ogol"] * 2}) if i[0] == "error"]) == 2)
base = cl.indicators_table(raw).iloc[-1]
raw_before = raw.copy()
same = cl.indicators_table(cl.apply_scenario(raw, col)).iloc[-1]
_ = cl.apply_scenario(raw, col, 1000, 100, 100, 10)
check("Scenariusz bez zmian = dane wejściowe; oryginał nie jest modyfikowany", np.allclose(base.fillna(-9), same.fillna(-9)) and raw.equals(raw_before))
r_cap = cl.indicators_table(cl.apply_scenario(raw, col, dokapitalizowanie=2000)).iloc[-1]
r_pay = cl.indicators_table(cl.apply_scenario(raw, col, splata_kr=500)).iloc[-1]
r_ref = cl.indicators_table(cl.apply_scenario(raw, col, refinansowanie=1000)).iloc[-1]
r_cost = cl.indicators_table(cl.apply_scenario(raw, col, obnizka_kosztow_pct=10)).iloc[-1]
check("Dokapitalizowanie: spada zadłużenie X2, rośnie płynność X3 i X46", r_cap["X2"] < base["X2"] and r_cap["X3"] > base["X3"] and r_cap["X46"] > base["X46"])
check("Spłata zobowiązań: spada zadłużenie X2 i zobowiązania kr. w dniach sprzedaży X62", r_pay["X2"] < base["X2"] and r_pay["X62"] < base["X62"])
check("Refinansowanie: rośnie płynność X3, X46 i spada X62, X2 bez zmian", r_ref["X3"] > base["X3"] and r_ref["X46"] > base["X46"] and r_ref["X62"] < base["X62"] and np.isclose(r_ref["X2"], base["X2"]))
check("Obniżka kosztów: rośnie ROA X1, X35, spada X58; marża brutto X56 bez zmian", r_cost["X1"] > base["X1"] and r_cost["X35"] > base["X35"] and r_cost["X58"] < base["X58"] and np.isclose(r_cost["X56"], base["X56"]))
p0 = cl.predict_proba(B["5year"], bad)[0]
p1 = cl.predict_proba(B["5year"], pd.DataFrame([cl.indicators_table(cl.apply_scenario(raw, col, 3000, 0, 0, 10)).iloc[-1]]))[0]
check("Scenariusz naprawczy obniża ryzyko firmy w kryzysie", p1 < p0, f"{p0:.1%} → {p1:.1%}")

# 8. skoring wielu firm ----------------------------------------------------------------------------------------
tbl = pd.concat([bad, good, bad.assign(**{f: np.nan for f in cl.FEATURES[:6]})], ignore_index=True)
sc = cl.score_table(B, tbl)
check("Skoring: firma w kryzysie 3 alarmy, zdrowa 0, firma z >4 brakami bez wyniku",
      sc["alarmy_z_3"].iloc[0] == 3 and sc["alarmy_z_3"].iloc[1] == 0 and sc["najwyzsza_strefa"].iloc[2] == "brak wyniku")

print(f"\nWynik: {sum(results)}/{len(results)} testów zaliczonych.")
raise SystemExit(0 if all(results) else 1)
