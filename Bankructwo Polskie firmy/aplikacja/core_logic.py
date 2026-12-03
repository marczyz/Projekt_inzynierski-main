"""
Logika aplikacji bez Streamlita (dzięki temu można ją testować osobno – test_model.py).

Zawiera: opisy 13 wskaźników, przeliczanie danych finansowych na wskaźniki, ładowanie 3 modeli
(horyzonty 1, 2 i 3 lata), liczenie prawdopodobieństwa, klasy ryzyka względem progu modelu,
wpływ pojedynczych wskaźników, prognozę trendu i ewaluację.

Modele pochodzą z notatnika „Porównanie 4 modeli ML” (rozdz. 15–16). W zbiorze UCI „Polish companies
bankruptcy” każda baza oznacza inny horyzont prognozy:

    5year  – wskaźniki z ostatniego roku, etykieta = status firmy po 1 roku   -> ryzyko w horyzoncie 1 roku
    4year  – etykieta = status firmy po 2 latach                              -> ryzyko w horyzoncie 2 lat
    3year  – etykieta = status firmy po 3 latach                              -> ryzyko w horyzoncie 3 lat
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             roc_auc_score)

HERE = Path(__file__).resolve().parent

# WAŻNE: kolejność jak przy trenowaniu modeli (feature_names w plikach .joblib)
FEATURES = ["X1", "X2", "X3", "X5", "X6", "X24", "X29", "X34", "X35", "X46", "X56", "X58", "X62"]

# Wskaźniki, których braki w treningu uzupełniano medianą (wariant „hybryda” w modelu 4year).
# Pozostałe braki model obsługuje natywnie (NaN).
MEDIAN_IMPUTED = ["X1", "X2", "X3", "X6", "X29", "X35"]

MAX_MISSING = 4   # ile z 13 wskaźników może być niedostępnych; w danych treningowych puste sprawozdania
                  # (7–9 braków) to „praktycznie puste rekordy” – takich firm nie oceniamy

# Horyzonty: klucz = nazwa bazy w notatniku
HORIZONS = {
    "5year": dict(years=1, label="1 rok", file="model_bankructwo_13wsk_5year.joblib"),
    "4year": dict(years=2, label="2 lata", file="model_bankructwo_13wsk_4year.joblib"),
    "3year": dict(years=3, label="3 lata", file="model_bankructwo_13wsk_3year.joblib"),
}
HORIZON_KEYS = list(HORIZONS)              # kolejność: 1 rok, 2 lata, 3 lata


# ----------------------------------------------------------------------------
# Opisy wskaźników (numeracja X1…X64 jak w zbiorze UCI; w plikach .arff nazywają się Attr1…Attr64)
# ----------------------------------------------------------------------------
INDICATORS = {
    "X1": dict(
        group="Rentowność", name="Rentowność aktywów netto (ROA)", short="ROA (zysk netto/aktywa)",
        formula="Zysk netto / Aktywa ogółem",
        info="Ile zysku netto firma wypracowuje z każdej złotówki majątku. Wartość ujemna = firma ma stratę. "
             "Klasyczna miara rentowności – im wyżej, tym bezpieczniej."),
    "X2": dict(
        group="Zadłużenie", name="Wskaźnik zadłużenia ogólnego", short="Zadłużenie ogólne",
        formula="Zobowiązania ogółem / Aktywa ogółem",
        info="Jaka część majątku firmy jest sfinansowana długiem. Powyżej 1 oznacza, że zobowiązania przewyższają "
             "majątek (ujemny kapitał własny). Im wyżej, tym większe ryzyko."),
    "X3": dict(
        group="Płynność", name="Kapitał pracujący do aktywów", short="Kapitał pracujący/aktywa",
        formula="(Aktywa obrotowe − Zobowiązania krótkoterminowe) / Aktywa ogółem",
        info="Czy po spłaceniu bieżących długów firmie zostaje „zapas” aktywów obrotowych. Wartość ujemna = "
             "krótkoterminowe długi są większe niż aktywa obrotowe (problem z płynnością)."),
    "X5": dict(
        group="Płynność", name="Zapas płynności w dniach", short="Płynność (dni)",
        formula="[(Środki pieniężne + Papiery krótkoterminowe + Należności − Zobowiązania krótkoterminowe) "
                "/ (Koszty operacyjne − Amortyzacja)] × 365",
        info="Przez ile dni firma mogłaby pokrywać codzienne koszty operacyjne z płynnych środków, po spłacie "
             "zobowiązań krótkoterminowych. Wartość ujemna = niedobór płynności."),
    "X6": dict(
        group="Rentowność", name="Zysk zatrzymany do aktywów", short="Zysk zatrzymany/aktywa",
        formula="Zysk zatrzymany (niepodzielony) / Aktywa ogółem",
        info="Ile skumulowanych, niewypłaconych zysków przypada na złotówkę majątku. Wysoka wartość = firma od "
             "lat zarabia i reinwestuje; ujemna = skumulowane straty. W danych wiele firm ma tu 0."),
    "X24": dict(
        group="Rentowność", name="Rentowność aktywów (3 lata)", short="Rentowność akt. (3 lata)",
        formula="Zysk brutto z ostatnich 3 lat (suma) / Aktywa ogółem",
        info="Zysk brutto zsumowany za 3 lata do majątku firmy – ocenia trwałość rentowności, nie tylko ostatni rok. "
             "Brak wartości oznacza firmę bez 3-letniej historii."),
    "X29": dict(
        group="Wielkość", name="Wielkość firmy (log aktywów)", short="Wielkość (ln aktywów)",
        formula="ln(Aktywa ogółem) – aktywa w mln zł",
        info="Logarytm naturalny aktywów, czyli miara wielkości firmy. Większe firmy są zwykle odporniejsze. "
             "Zakładamy, że w zbiorze aktywa są w mln zł (mediana zbioru ≈ e^4,2 ≈ 65 mln zł)."),
    "X34": dict(
        group="Koszty", name="Koszty operacyjne do zobowiązań", short="Koszty oper./zobowiązania",
        formula="Koszty operacyjne / Zobowiązania ogółem",
        info="Relacja kosztów prowadzenia działalności do całkowitego zadłużenia. Niska wartość oznacza, że dług "
             "jest duży w stosunku do skali działalności."),
    "X35": dict(
        group="Rentowność", name="Rentowność aktywów ze sprzedaży", short="Zysk ze sprzedaży/aktywa",
        formula="Zysk ze sprzedaży / Aktywa ogółem",
        info="Jak efektywnie majątek firmy generuje zysk ze sprzedaży (przed kosztami finansowymi i podatkiem)."),
    "X46": dict(
        group="Płynność", name="Płynność szybka", short="Płynność szybka",
        formula="(Aktywa obrotowe − Zapasy) / Zobowiązania krótkoterminowe",
        info="Czy firma ma czym szybko spłacić bieżące długi bez wyprzedawania zapasów. Wartość ok. 1 lub więcej "
             "jest zwykle bezpieczna."),
    "X56": dict(
        group="Koszty", name="Marża brutto na sprzedaży", short="Marża brutto",
        formula="(Przychody − Koszt sprzedanych produktów) / Przychody",
        info="Jaka część przychodów zostaje po pokryciu bezpośrednich kosztów sprzedanych produktów."),
    "X58": dict(
        group="Koszty", name="Udział kosztów w przychodach", short="Koszty/przychody",
        formula="Koszty całkowite / Przychody ze sprzedaży ogółem",
        info="Poniżej 1 – firma wychodzi na plus, powyżej 1 – koszty przewyższają przychody (strata)."),
    "X62": dict(
        group="Płynność", name="Zobowiązania krótkoterminowe w dniach sprzedaży", short="Zobow. kr. (dni sprzedaży)",
        formula="Zobowiązania krótkoterminowe × 365 / Przychody ze sprzedaży",
        info="Ile dni sprzedaży „kosztują” bieżące zobowiązania. Wysoka wartość = firma jest silnie obciążona "
             "krótkim długiem względem tego, ile sprzedaje."),
}

# Surowe dane z bilansu / rachunku wyników: (klucz, etykieta, skąd wziąć)
RAW = [
    ("przychody", "Przychody ze sprzedaży", "Rachunek zysków i strat"),
    ("koszt_sprzedanych", "Koszt sprzedanych produktów/towarów", "RZiS"),
    ("zysk_sprzedaz", "Zysk ze sprzedaży", "RZiS (przychody − koszt sprzedanych − koszty sprzedaży i zarządu)"),
    ("zysk_brutto", "Zysk brutto (przed opodatkowaniem)", "RZiS"),
    ("zysk_netto", "Zysk netto", "RZiS"),
    ("koszty_oper", "Koszty operacyjne", "RZiS (koszty działalności operacyjnej)"),
    ("koszty_calk", "Koszty całkowite", "Wszystkie koszty działalności (operacyjne + finansowe + pozostałe)"),
    ("amortyzacja", "Amortyzacja", "RZiS / rachunek przepływów pieniężnych"),
    ("aktywa", "Aktywa ogółem", "Bilans"),
    ("aktywa_obr", "Aktywa obrotowe", "Bilans"),
    ("zapasy", "Zapasy", "Bilans"),
    ("srodki", "Środki pieniężne + papiery wartościowe krótkoterminowe", "Bilans"),
    ("naleznosci", "Należności krótkoterminowe", "Bilans"),
    ("zob_kr", "Zobowiązania krótkoterminowe", "Bilans"),
    ("zob_ogol", "Zobowiązania ogółem", "Bilans (zobowiązania i rezerwy lub same zobowiązania)"),
    ("zysk_zatrzymany", "Zysk zatrzymany (niepodzielony)", "Bilans – kapitał własny: zyski z lat ubiegłych"),
    ("zysk_brutto_3l", "Zysk brutto z 3 lat (suma) – opcjonalnie",
     "Wypełnij tylko dla lat, dla których w tabeli nie ma 3 kolejnych lat zysku brutto"),
]
RAW_KEYS = [k for k, _, _ in RAW]
RAW_LABELS = {k: lbl for k, lbl, _ in RAW}

UNIT_FACTORS = {"tys. zł": 1e-3, "mln zł": 1.0, "zł": 1e-6}   # przelicznik na mln zł (potrzebny tylko do X29)


# ----------------------------------------------------------------------------
# Przykładowe dane (tys. zł) – 5 lat, żeby wykresy miały co pokazać
# ----------------------------------------------------------------------------
_DET = {  # firma, która z roku na rok traci rentowność i wpada w stratę (t-4 … t), tys. zł
    "przychody":         [10000, 10800, 11000, 9800, 8200],
    "koszt_sprzedanych": [7000, 7500, 7900, 7600, 6800],
    "zysk_sprzedaz":     [1400, 1500, 1000, 0, -900],
    "zysk_brutto":       [1000, 1030, 500, -620, -1650],
    "zysk_netto":        [810, 835, 400, -620, -1650],
    "koszty_oper":       [8800, 9550, 10200, 10000, 9300],
    "koszty_calk":       [9000, 9770, 10500, 10420, 9850],
    "amortyzacja":       [400, 420, 450, 450, 450],
    "aktywa":            [8000, 8600, 9400, 9500, 9000],
    "aktywa_obr":        [3500, 3800, 4200, 4000, 3500],
    "zapasy":            [900, 1000, 1300, 1500, 1500],
    "srodki":            [700, 650, 500, 200, 80],
    "naleznosci":        [1600, 1750, 1900, 1700, 1300],
    "zob_kr":            [2300, 2700, 3300, 3900, 4300],
    "zob_ogol":          [3800, 4500, 5400, 6200, 6900],
    "zysk_zatrzymany":   [2500, 3300, 3650, 3030, 1380],
}
EXAMPLE_KINDS = ["Firma pogarszająca się", "Firma zdrowa", "Firma poprawiająca się", "Puste (własne dane)"]


def example_data(kind: str, n_years: int, last_year: int) -> pd.DataFrame:
    """Tabela (wiersze = pozycje RAW, kolumny = lata) z przykładowymi danymi, w tys. zł."""
    n_years = max(1, min(5, n_years))
    if kind == EXAMPLE_KINDS[0]:
        cols = {k: list(v) for k, v in _DET.items()}
    elif kind == EXAMPLE_KINDS[1]:   # struktura z „dobrego” pierwszego roku, wzrost 5% rocznie
        cols = {k: [v[0] * 1.05 ** i for i in range(5)] for k, v in _DET.items()}
    elif kind == EXAMPLE_KINDS[2]:   # odwrócona historia firmy pogarszającej się
        cols = {k: list(reversed(v)) for k, v in _DET.items()}
    else:
        cols = {k: [np.nan] * 5 for k in RAW_KEYS}
    cols["zysk_brutto_3l"] = [np.nan] * 5
    years = [int(last_year) - (n_years - 1 - j) for j in range(n_years)]
    df = pd.DataFrame({str(y): [cols[k][5 - n_years + j] for k in RAW_KEYS]
                       for j, y in enumerate(years)}, index=RAW_KEYS).astype(float).round(0)
    return df


# ----------------------------------------------------------------------------
# Wskaźniki
# ----------------------------------------------------------------------------
def div(a, b):
    """Bezpieczne dzielenie – NaN przy braku danych lub dzieleniu przez 0."""
    if a is None or b is None or pd.isna(a) or pd.isna(b) or b == 0:
        return np.nan
    return a / b


def compute_indicators(d: dict, assets_to_mln: float = 1e-3) -> dict:
    """
    Wylicza 13 wskaźników modelu z danych finansowych (wzory wg opisu zbioru UCI).
    `d` – słownik z kluczami RAW (zysk_brutto_3l = suma zysku brutto z 3 lat),
    `assets_to_mln` – przelicznik jednostki kwot na mln zł (tylko dla X29 = ln(aktywa w mln zł)).
    NaN w danych wejściowych propaguje się do NaN we wskaźniku.
    """
    g = lambda k: d.get(k, np.nan)           # noqa: E731
    aktywa = g("aktywa")
    attr5 = div(g("srodki") + g("naleznosci") - g("zob_kr"), g("koszty_oper") - g("amortyzacja"))
    a_mln = aktywa * assets_to_mln if pd.notna(aktywa) else np.nan
    return {
        "X1": div(g("zysk_netto"), aktywa),
        "X2": div(g("zob_ogol"), aktywa),
        "X3": div(g("aktywa_obr") - g("zob_kr"), aktywa),
        "X5": attr5 * 365 if pd.notna(attr5) else np.nan,
        "X6": div(g("zysk_zatrzymany"), aktywa),
        "X24": div(g("zysk_brutto_3l"), aktywa),
        "X29": float(np.log(a_mln)) if pd.notna(a_mln) and a_mln > 0 else np.nan,
        "X34": div(g("koszty_oper"), g("zob_ogol")),
        "X35": div(g("zysk_sprzedaz"), aktywa),
        "X46": div(g("aktywa_obr") - g("zapasy"), g("zob_kr")),
        "X56": div(g("przychody") - g("koszt_sprzedanych"), g("przychody")),
        "X58": div(g("koszty_calk"), g("przychody")),
        "X62": div(g("zob_kr") * 365 if pd.notna(g("zob_kr")) else np.nan, g("przychody")),
    }


def indicators_table(raw: pd.DataFrame, unit: str = "tys. zł") -> pd.DataFrame:
    """
    raw: wiersze = klucze RAW, kolumny = lata -> DataFrame (index = rok int, kolumny = FEATURES).
    Zysk brutto z 3 lat (X24): suma zysku brutto z roku t, t-1, t-2, jeśli wszystkie 3 lata są w tabeli;
    w przeciwnym razie wartość z opcjonalnego wiersza „zysk_brutto_3l”; w przeciwnym razie brak (NaN).
    """
    factor = UNIT_FACTORS[unit]
    years = [int(c) for c in raw.columns]
    rows = {}
    for col, yr in zip(raw.columns, years):
        d = {k: (float(raw.loc[k, col]) if pd.notna(raw.loc[k, col]) else np.nan) for k in RAW_KEYS}
        prev = [str(yr - 1), str(yr - 2)]
        if all(p in raw.columns for p in prev):
            vals = [raw.loc["zysk_brutto", c] for c in [col] + prev]
            d["zysk_brutto_3l"] = float(sum(vals)) if all(pd.notna(v) for v in vals) else d["zysk_brutto_3l"]
        rows[yr] = compute_indicators(d, factor)
    return pd.DataFrame(rows).T[FEATURES].astype(float)


# ----------------------------------------------------------------------------
# Modele, kalibracja, strefy ryzyka
# ----------------------------------------------------------------------------
ZONE_NAMES = ["NISKIE", "PODWYŻSZONE", "WYSOKIE", "BARDZO WYSOKIE"]
ZONE_COLORS = ["#2e9e5b", "#e0a526", "#d64545", "#9b1c1c"]
ZONE_HELP = {
    "NISKIE": "wynik poniżej progu „czułości 85%” (powyżej niego mieści się 85% bankrutów ze zbioru uczącego, wg predykcji out-of-fold)",
    "PODWYŻSZONE": "wynik między progiem „czułości 85%” a progiem alarmu",
    "WYSOKIE": "wynik od progu alarmu (maksimum F1 na predykcjach out-of-fold) do 50%",
    "BARDZO WYSOKIE": "wynik od 50% wzwyż",
}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _apply_cal(spec: dict, p):
    """Kalibracja wyniku modelu: identity albo skalowanie Platta (parametry z predykcji out-of-fold)."""
    p = np.asarray(p, dtype=float)
    if spec.get("method") == "platt":
        return 1 / (1 + np.exp(-(spec["a"] * _logit(p) + spec["b"])))
    return p


def load_bundle(path: str) -> dict:
    """Wczytuje model zapisany jako {'pipeline', 'threshold', 'feature_names', 'metryki_test', ...}."""
    obj = joblib.load(path)
    if not isinstance(obj, dict) or "pipeline" not in obj:
        raise ValueError(f"Plik {path} nie ma oczekiwanego formatu {{'pipeline': ..., 'threshold': ...}}.")
    names = list(obj.get("feature_names") or FEATURES)
    return {
        "pipeline": obj["pipeline"],
        "threshold_raw": float(obj["threshold"]),
        "feature_names": names,
        "meta": {k: v for k, v in obj.items() if k not in ("pipeline", "threshold", "feature_names")},
    }


def load_calibration() -> dict:
    return json.loads((HERE / "dane" / "kalibracja.json").read_text(encoding="utf-8"))["horizons"]


def load_all(model_dir: str | Path | None = None) -> dict:
    """Wczytuje 3 modele + kalibrację, progi i strefy (dane/kalibracja.json – tworzy analiza_modeli.py)."""
    model_dir = Path(model_dir) if model_dir else HERE / "modele"
    cal = load_calibration()
    out = {}
    for key, h in HORIZONS.items():
        b = load_bundle(str(model_dir / h["file"]))
        assert b["feature_names"] == FEATURES, f"Model {key}: inna lista/kolejność wskaźników niż w aplikacji"
        info = cal[key]
        assert abs(info["threshold_raw_f1"] - b["threshold_raw"]) < 1e-9, f"Model {key}: kalibracja nie pasuje do pliku modelu"
        b["info"] = info
        b["cal"] = info["calibration"]
        t = info["thresholds"]
        b["cuts"] = [t["low"], t["alarm"], t["very_high"]]      # granice stref (skala skalibrowana)
        b["threshold"] = t["alarm"]                              # próg alarmu (skalibrowany)
        out[key] = b
    return out


def load_reference() -> dict:
    """Rozkłady wskaźników (zbiory treningowe 3 baz): mediany, kwantyle, mediany firm zdrowych i bankrutów."""
    return json.loads((HERE / "dane" / "referencja.json").read_text(encoding="utf-8"))


def predict_raw(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Surowy wynik modelu (klasa 1). NaN pozostają NaN – modele obsługują je natywnie
    (4year: wskaźniki z MEDIAN_IMPUTED uzupełnia mediana wewnątrz pipeline'u)."""
    X = X[FEATURES].astype(float)
    pipe = bundle["pipeline"]
    proba = pipe.predict_proba(X)
    classes = list(getattr(pipe, "classes_", [0, 1]))
    return proba[:, classes.index(1) if 1 in classes else -1]


def predict_proba(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    """Skalibrowane prawdopodobieństwo bankructwa (w skali próby, z której uczono model)."""
    return _apply_cal(bundle["cal"], predict_raw(bundle, X))


def predict_rows(bundle: dict, ind: pd.DataFrame, max_missing: int = MAX_MISSING) -> pd.Series:
    """Prawdopodobieństwa dla wierszy ind; NaN, gdy brakuje więcej niż max_missing wskaźników."""
    out = pd.Series(np.nan, index=ind.index, dtype=float)
    ok = ind[FEATURES].isna().sum(axis=1) <= max_missing
    if ok.any():
        out[ok] = predict_proba(bundle, ind.loc[ok, FEATURES])
    return out


def predict_all(bundles: dict, ind: pd.DataFrame) -> pd.DataFrame:
    """Tabela: wiersze = lata, kolumny = klucze horyzontów, wartości = prawdopodobieństwo."""
    return pd.DataFrame({k: predict_rows(bundles[k], ind) for k in HORIZON_KEYS})


def adjust_prior(p, prevalence_sample: float, prevalence_target: float):
    """
    Przeliczenie prawdopodobieństwa z próby (gdzie bankruci to prevalence_sample) na populację,
    w której bankruci stanowią prevalence_target (korekta szans – standardowa korekta prior shift).
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    odds = p / (1 - p) * (prevalence_target / (1 - prevalence_target)) / (prevalence_sample / (1 - prevalence_sample))
    return odds / (1 + odds)


def zone_index(p: float, cuts) -> int:
    """0 = NISKIE … 3 = BARDZO WYSOKIE (granice: czułość 85%, próg F1, 50%)."""
    return int(sum(p >= c for c in cuts))


def risk_label(p: float, bundle_or_cuts):
    """Strefa ryzyka dla skalibrowanego wyniku p – granice stref są specyficzne dla horyzontu."""
    cuts = bundle_or_cuts["cuts"] if isinstance(bundle_or_cuts, dict) else bundle_or_cuts
    i = zone_index(p, cuts)
    return ZONE_NAMES[i], ZONE_COLORS[i]


def zone_stats(bundle: dict, name: str) -> dict:
    """Rzeczywiste odsetki bankructw w strefie na zbiorze testowym (n, bankruci, odsetek, przedział 95%)."""
    return next(z for z in bundle["info"]["zones"] if z["name"] == name)


def typical_firm(ref: dict) -> pd.Series:
    return pd.Series({f: ref["median"][f] for f in FEATURES})


def swap_impacts(bundle: dict, base: pd.Series, other: pd.Series):
    """
    Dla każdego wskaźnika: o ile zmieni się prawdopodobieństwo, gdy w firmie `base`
    zamienimy TYLKO ten wskaźnik na wartość z `other` (reszta bez zmian).
    Zwraca (Series zmian, p_base). To analiza „po jednym”, więc zmiany nie muszą się sumować.
    """
    base = base[FEATURES].astype(float)
    rows = []
    for f in FEATURES:
        r = base.copy()
        r[f] = other[f]
        rows.append(r)
    P = predict_proba(bundle, pd.DataFrame(rows, columns=FEATURES))
    p0 = float(predict_proba(bundle, base.to_frame().T)[0])
    return pd.Series(P - p0, index=FEATURES), p0


def percentile_of(ref: dict, f: str, v: float) -> float:
    """Jaki odsetek firm w danych treningowych ma wartość wskaźnika f niższą niż v (0–100)."""
    if pd.isna(v):
        return np.nan
    q = np.asarray(ref["quantiles"][f])
    return float(np.interp(v, q, np.linspace(0, 100, len(q)), left=0, right=100))


def drivers_table(bundle: dict, row: pd.Series, ref: dict) -> pd.DataFrame:
    """
    Diagnoza firmy: dla każdego wskaźnika – wartość, percentyl wśród firm z danych, mediana firm zdrowych
    i bankrutów oraz wpływ na ryzyko (p.p.; dodatni = podnosi ryzyko względem wartości typowej).
    """
    imp, _ = swap_impacts(bundle, row, typical_firm(ref))
    rows = []
    for f in FEATURES:
        rows.append(dict(
            wskaznik=f, nazwa=INDICATORS[f]["name"], grupa=INDICATORS[f]["group"], wartosc=row[f],
            percentyl=percentile_of(ref, f, row[f]), mediana_zdrowych=ref["median_healthy"][f],
            mediana_bankrutow=ref["median_bankrupt"][f], wplyw_pp=-imp[f] * 100))
    return pd.DataFrame(rows).sort_values("wplyw_pp", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Kontrola jakości danych wejściowych
# ----------------------------------------------------------------------------
def check_raw(d: dict) -> list[tuple[str, str]]:
    """Kontrola spójności księgowej danych jednego roku. Zwraca listę (poziom, komunikat); poziom: error|warning."""
    g = lambda k: d.get(k, np.nan)           # noqa: E731
    ok = lambda *ks: all(pd.notna(g(k)) for k in ks)   # noqa: E731
    out = []
    if ok("aktywa") and g("aktywa") <= 0:
        out.append(("error", "Aktywa ogółem muszą być dodatnie."))
    if ok("przychody") and g("przychody") <= 0:
        out.append(("warning", "Przychody ≤ 0 – wskaźniki oparte na przychodach (X56, X58, X62) nie będą policzone."))
    if ok("aktywa_obr", "aktywa") and g("aktywa_obr") > g("aktywa") * 1.001:
        out.append(("error", "Aktywa obrotowe są większe niż aktywa ogółem."))
    if ok("zob_kr", "zob_ogol") and g("zob_kr") > g("zob_ogol") * 1.001:
        out.append(("error", "Zobowiązania krótkoterminowe są większe niż zobowiązania ogółem."))
    if ok("zapasy", "srodki", "naleznosci", "aktywa_obr") and g("zapasy") + g("srodki") + g("naleznosci") > g("aktywa_obr") * 1.02:
        out.append(("warning", "Zapasy + środki pieniężne + należności przekraczają aktywa obrotowe."))
    if ok("koszty_calk", "koszty_oper") and g("koszty_calk") < g("koszty_oper") * 0.999:
        out.append(("warning", "Koszty całkowite są mniejsze niż koszty operacyjne (powinny je obejmować)."))
    if ok("amortyzacja", "koszty_oper") and g("amortyzacja") > g("koszty_oper"):
        out.append(("warning", "Amortyzacja jest większa niż koszty operacyjne."))
    if ok("koszt_sprzedanych", "przychody") and g("przychody") > 0 and g("koszt_sprzedanych") > 1.5 * g("przychody"):
        out.append(("warning", "Koszt sprzedanych produktów > 150% przychodów – sprawdź jednostki."))
    if ok("zob_ogol", "aktywa") and g("aktywa") > 0 and g("zob_ogol") > 5 * g("aktywa"):
        out.append(("warning", "Zobowiązania ogółem są ponad 5× większe niż aktywa – sprawdź dane."))
    if ok("zysk_netto", "zysk_brutto") and g("zysk_brutto") > 0 and g("zysk_netto") > g("zysk_brutto") * 1.001:
        out.append(("warning", "Zysk netto jest większy niż zysk brutto przy dodatnim wyniku – sprawdź podatek."))
    return out


def out_of_range(ref: dict, row: pd.Series) -> list[str]:
    """Wskaźniki spoza zakresu 1.–99. percentyla danych treningowych (model mniej wiarygodny)."""
    return [f for f in FEATURES if pd.notna(row[f]) and not (ref["q01"][f] <= row[f] <= ref["q99"][f])]


# ----------------------------------------------------------------------------
# Scenariusze „co jeśli” (na ostatnim roku sprawozdawczym)
# ----------------------------------------------------------------------------
TAX = 0.19   # stawka CIT użyta tylko do przeliczenia oszczędności kosztów na zysk netto


def apply_scenario(raw: pd.DataFrame, col: str, dokapitalizowanie=0.0, splata_kr=0.0, refinansowanie=0.0, obnizka_kosztow_pct=0.0):
    """
    Zwraca kopię tabeli raw z zmienionymi danymi w kolumnie `col`. Założenia (uproszczone, jednoroczne):
      * dokapitalizowanie A: +A gotówki, +A aktywów (kapitał własny rośnie, zobowiązania bez zmian),
      * spłata zobowiązań krótkoterminowych A gotówką: −A gotówki, aktywów, zobowiązań kr. i ogółem,
      * refinansowanie A: A zobowiązań krótkoterminowych przechodzi w długoterminowe (zob. ogółem bez zmian),
      * obniżka kosztów operacyjnych o x%: zysk rośnie o zaoszczędzoną kwotę (netto po CIT 19%, gdy zysk brutto > 0);
        koszt sprzedanych produktów (marża brutto X56) i skumulowany zysk zatrzymany bez zmian.
    """
    r = raw.copy()
    v = lambda k: float(r.loc[k, col]) if pd.notna(r.loc[k, col]) else np.nan    # noqa: E731
    def add(k, x):
        r.loc[k, col] = (0.0 if pd.isna(v(k)) else v(k)) + x
    A = float(dokapitalizowanie)
    if A:
        for k in ("srodki", "aktywa", "aktywa_obr"):
            add(k, A)
    S = float(splata_kr)
    if S:
        for k in ("srodki", "aktywa", "aktywa_obr", "zob_kr", "zob_ogol"):
            add(k, -S)
    R = float(refinansowanie)
    if R:
        add("zob_kr", -R)
    p = float(obnizka_kosztow_pct)
    if p and pd.notna(v("koszty_oper")):
        dk = v("koszty_oper") * p / 100
        for k in ("koszty_oper", "koszty_calk"):
            if pd.notna(v(k)):
                add(k, -dk)
        for k in ("zysk_sprzedaz", "zysk_brutto"):
            if pd.notna(v(k)):
                add(k, dk)
        if pd.notna(v("zysk_netto")):
            gross_after = v("zysk_brutto") if pd.notna(v("zysk_brutto")) else 1.0
            add("zysk_netto", dk * (1 - TAX) if gross_after > 0 else dk)
    return r


# ----------------------------------------------------------------------------
# Skoring wielu firm (tabela: 1 wiersz = 1 firma)
# ----------------------------------------------------------------------------
def score_table(bundles: dict, ind: pd.DataFrame, max_missing: int = MAX_MISSING) -> pd.DataFrame:
    """Dla tabeli wskaźników (kolumny FEATURES) zwraca prawdopodobieństwa i strefy dla 3 horyzontów."""
    out = pd.DataFrame(index=ind.index)
    out["braki_wskaznikow"] = ind[FEATURES].isna().sum(axis=1)
    zi = {}
    for k in HORIZON_KEYS:
        p = predict_rows(bundles[k], ind, max_missing)
        out[f"ryzyko_{HORIZONS[k]['years']}"] = p
        zi[k] = p.apply(lambda x: np.nan if pd.isna(x) else zone_index(x, bundles[k]["cuts"]))
        out[f"strefa_{HORIZONS[k]['years']}"] = zi[k].apply(lambda i: "brak wyniku" if pd.isna(i) else ZONE_NAMES[int(i)])
    Z = pd.DataFrame(zi)
    out["alarmy_z_3"] = (Z >= 2).sum(axis=1).where(Z.notna().all(axis=1))
    out["najwyzsza_strefa"] = Z.max(axis=1).apply(lambda i: "brak wyniku" if pd.isna(i) else ZONE_NAMES[int(i)])
    return out


# ----------------------------------------------------------------------------
# Prognoza trendu
# ----------------------------------------------------------------------------
def forecast_indicators(ind: pd.DataFrame, n_ahead: int, damping: float) -> pd.DataFrame:
    """
    Przedłuża trend liniowy każdego wskaźnika na kolejne lata.
      damping = 0   -> „nic się nie zmienia” (wskaźniki zostają na poziomie ostatniego roku)
      damping = 1   -> trend utrzymany bez zmian
      0 < d < 1     -> trend stopniowo wygasa
    Wartości są ograniczone do rozsądnego zakresu wokół historii.
    """
    years = ind.index.to_numpy(dtype=float)
    last = years.max()
    future = np.arange(last + 1, last + 1 + n_ahead)
    out = pd.DataFrame(index=future.astype(int), columns=ind.columns, dtype=float)
    steps = np.arange(1, n_ahead + 1)
    eff = np.cumsum(np.power(float(damping), steps))
    for col in ind.columns:
        y = ind[col].to_numpy(dtype=float)
        ok = ~np.isnan(y)
        if ok.sum() == 0:
            continue
        base = y[ok][-1]
        if ok.sum() == 1:
            out[col] = base
            continue
        slope, _ = np.polyfit(years[ok], y[ok], 1)
        pred = base + slope * eff
        lo, hi = y[ok].min(), y[ok].max()
        span = max(hi - lo, abs(y[ok]).mean() * 0.1, 1e-6)
        out[col] = np.clip(pred, lo - span, hi + span)
    return out


# ----------------------------------------------------------------------------
# Ewaluacja na danych z etykietami
# ----------------------------------------------------------------------------
def evaluate(y, p, thr: float) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    res = dict(n=int(len(y)), n_pos=int(y.sum()), TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
               recall=tp / (tp + fn) if tp + fn else np.nan,
               precision=tp / (tp + fp) if tp + fp else np.nan,
               brier=float(brier_score_loss(y, p)))
    if 0 < y.sum() < len(y):
        res["AP"] = float(average_precision_score(y, p))
        res["ROC_AUC"] = float(roc_auc_score(y, p))
    return res


CAL_EDGES = [0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.0001]


def calibration_table(y, p, edges=CAL_EDGES) -> pd.DataFrame:
    """Średnie przewidywane prawdopodobieństwo vs rzeczywisty odsetek bankructw w przedziałach."""
    d = pd.DataFrame({"y": np.asarray(y).astype(int), "p": np.asarray(p, dtype=float)})
    d["bin"] = pd.cut(d["p"], bins=edges, right=False)
    g = d.groupby("bin", observed=True).agg(n=("y", "size"), n_pos=("y", "sum"),
                                            pred=("p", "mean"), obs=("y", "mean")).reset_index()
    g["label"] = [f"{int(round(b.left * 100))}–{min(100, int(round(b.right * 100)))}%" for b in g["bin"]]
    return g


def threshold_curve(y, p, thresholds) -> pd.DataFrame:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    rows = []
    for t in thresholds:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        rows.append(dict(threshold=t,
                         recall=tp / (tp + fn) if tp + fn else np.nan,
                         precision=tp / (tp + fp) if tp + fp else np.nan,
                         false_alarm=fp / (fp + tn) if fp + tn else np.nan))
    return pd.DataFrame(rows)
