from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import core_logic as cl
from core_logic import (EXAMPLE_KINDS, FEATURES, HORIZON_KEYS, HORIZONS, INDICATORS, MAX_MISSING,
                        RAW_KEYS, RAW_LABELS, UNIT_FACTORS, ZONE_COLORS, ZONE_NAMES)

st.set_page_config(page_title="Ryzyko bankructwa", page_icon=str(Path(__file__).resolve().parent / "assets" / "favicon.png"), layout="centered", initial_sidebar_state="collapsed")

APP_DIR = Path(__file__).resolve().parent
H_NAME = {k: v["label"] for k, v in HORIZONS.items()}
UNIT_STEP = {"tys. zł": 100.0, "mln zł": 0.1, "zł": 100000.0}
SOFT = ["#d3efe0", "#f7e8bd", "#f5cdcd", "#e6b0b0"] 
INK, MUTED, LINE = "#0f1f33", "#64748b", "#e3e8ef"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, .stApp, .stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp button, .stApp input, .stApp textarea,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMetricValue"], .stApp [data-baseweb="tab"], .stApp summary p
{ font-family: 'Inter','Segoe UI',system-ui,-apple-system,sans-serif; }
.stApp [data-testid="stIconMaterial"], .stApp [class*="material-symbols"], .stApp span[translate="no"] { font-family: 'Material Symbols Rounded' !important; }
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stSidebar"],
[data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"], footer, #MainMenu { display: none !important; }
.block-container { max-width: 1040px; padding: 1.6rem 1.2rem 4rem; }
h1, h2, h3, h4 { letter-spacing: -0.01em; color: #0f1f33; }

/* nagłówek strony (pełna szerokość): pasek nawigacji + sekcja tytułowa */
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 0 !important; }
[data-testid="stMain"] > div:first-child, [data-testid="stAppViewContainer"] { padding-top: 0 !important; }
.site { position: relative; width: 100vw; left: 50%; margin: -1rem 0 1.2rem -50vw; }
.site .in { max-width: 1040px; margin: 0 auto; padding: 0 1.2rem; }
.site .nav { background: #fff; border-bottom: 1px solid #e3e8ef; }
.site .nav .in { height: 60px; display: flex; align-items: center; justify-content: space-between; }
.site .logo { font-size: 1.12rem; font-weight: 700; letter-spacing: -0.015em; color: #0f1f33; }
.site .logo span { color: #2f6db5; }
.site .links { display: flex; gap: 28px; height: 100%; }
.site .links div { display: flex; align-items: center; font-size: .88rem; font-weight: 500; color: #64748b; height: 100%; box-sizing: border-box; }
.site .links div.on { color: #1f3a5f; font-weight: 600; border-bottom: 3px solid #1f3a5f; padding-top: 3px; }
.site .hero { background: linear-gradient(180deg, #14304f 0%, #1f3a5f 100%); color: #fff; }
.site .hero .in { padding-top: 46px; padding-bottom: 40px; }
.site .eyebrow { font-size: .74rem; letter-spacing: .14em; text-transform: uppercase; color: #8fb0d6; font-weight: 600; }
.site h1.ttl { font-size: 2.35rem; line-height: 1.15; font-weight: 700; letter-spacing: -0.025em; color: #fff !important; margin: 10px 0 12px; padding: 0; }
.site .lead { max-width: 640px; font-size: 1.02rem; line-height: 1.6; color: #c3d3e6; margin: 0; }
.site .stats { display: flex; gap: 44px; margin-top: 28px; padding-top: 22px; border-top: 1px solid rgba(255,255,255,.16); }
.site .stat .n { font-size: 1.5rem; font-weight: 700; color: #fff; line-height: 1.1; }
.site .stat .l { font-size: .78rem; color: #8fb0d6; margin-top: 4px; }
@media (max-width: 700px) { .site .links { display: none; } .site h1.ttl { font-size: 1.7rem; } .site .hero .in { padding-top: 32px; padding-bottom: 28px; } .site .stats { gap: 22px; flex-wrap: wrap; } }

/* sekcje */
.sec { font-size: 1.05rem; font-weight: 700; color: #0f1f33; margin: 1.7rem 0 .55rem; }
.sub { color: #64748b; font-size: .9rem; margin: -.35rem 0 .8rem; }

/* karty wyniku */
.rcard { background: #fff; border: 1px solid #e3e8ef; border-radius: 16px; padding: 18px 20px 16px; box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%; }
.rcard .h { font-size: .74rem; letter-spacing: .09em; text-transform: uppercase; color: #64748b; font-weight: 600; }
.rcard .z { font-size: 1.25rem; font-weight: 700; margin-top: 6px; }
.rcard .p { font-size: 2.7rem; font-weight: 700; line-height: 1.05; color: #0f1f33; margin: .1rem 0 .2rem; }
.rcard .f { font-size: .8rem; color: #475569; line-height: 1.4; margin-top: 4px; }
.zbar { position: relative; display: flex; height: 10px; border-radius: 6px; margin: 20px 0 6px; }
.zbar > div { flex: 1; }
.zbar > div:first-child { border-radius: 6px 0 0 6px; } .zbar > div:nth-child(4) { border-radius: 0 6px 6px 0; }
.zmark { position: absolute; top: -7px; width: 4px; height: 24px; background: #0f1f33; border-radius: 2px; transform: translateX(-50%); box-shadow: 0 0 0 2px #fff; }
.zticks { position: relative; height: 16px; font-size: .68rem; color: #94a3b8; margin-bottom: 8px; }
.zticks span { position: absolute; transform: translateX(-50%); }

/* komunikat nagłówkowy */
.banner { border-radius: 14px; padding: 14px 18px; font-size: .97rem; line-height: 1.45; border: 1px solid; margin: .3rem 0 1.1rem; }
.banner b { font-weight: 700; }

/* małe elementy */
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .75rem; font-weight: 600; }
.drv { font-size: .92rem; line-height: 1.5; padding: 8px 0; border-bottom: 1px solid #eef1f5; }
.drv:last-child { border-bottom: 0; }
.drv .n { font-weight: 600; } .drv .m { color: #64748b; font-size: .82rem; }
.drv .d { float: right; font-weight: 700; }
div[data-testid="stMetric"] { background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; padding: 12px 16px; }
div[data-testid="stMetricLabel"] p { color: #64748b; font-size: .8rem; }
div[data-testid="stExpander"] { background: #fff; border: 1px solid #e3e8ef; border-radius: 14px; }
div[data-testid="stExpander"] summary { font-weight: 600; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="base-input"] { border-radius: 10px !important; }
.stButton > button, .stDownloadButton > button { border-radius: 10px; font-weight: 600; border: 1px solid #cfd7e3; }
.stDownloadButton > button:hover, .stButton > button:hover { border-color: #1f3a5f; color: #1f3a5f; }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border-radius: 12px; overflow: hidden; }
hr { margin: 1.4rem 0; border-color: #e3e8ef; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Ładowanie modeli…")
def load_models() -> dict:
    return cl.load_all()


def fmt_p(p):
    """Prawdopodobieństwo jako tekst; poniżej 1% „<1%” (tyle wynosi rozdzielczość kalibracji)."""
    if p is None or pd.isna(p):
        return "–"
    if p < 0.01:
        return "<1%"
    return f"{p * 100:.1f}%" if p < 0.10 else f"{p * 100:.0f}%"


def pct(x, d=1):
    return "–" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%"


def fmt_cut(c):
    return f"{c * 100:.1f}%" if c < 0.10 else f"{c * 100:.0f}%"


def section(title, sub=None):
    st.markdown(f"<div class='sec'>{title}</div>" + (f"<div class='sub'>{sub}</div>" if sub else ""), unsafe_allow_html=True)


def zone_bar_html(p, cuts):
    """Pasek 4 stref (wspólna skala 0–4) z markerem wyniku i progami modelu pod granicami."""
    pos = float(np.interp(p, [0] + list(cuts) + [1], [0, 1, 2, 3, 4])) / 4 * 100
    segs = "".join(f"<div style='background:{c}'></div>" for c in SOFT)
    ticks = "".join(f"<span style='left:{(i + 1) * 25}%'>{fmt_cut(c)}</span>" for i, c in enumerate(cuts))
    return f"<div class='zbar'>{segs}<div class='zmark' style='left:{pos:.1f}%'></div></div><div class='zticks'>{ticks}</div>"


def result_card(bundle, k, p):
    label, color = cl.risk_label(p, bundle)
    z = cl.zone_stats(bundle, label)
    note = ""
    if z["n"]:
        rate = pct(z["rate"], 0 if z["rate"] >= 0.1 else 1)
        note = f"W teście wśród firm w tej strefie zbankrutowało <b>{rate}</b> ({z['bankrupt']} z {z['n']})."
    return (f"<div class='rcard'><div class='h'>Horyzont {H_NAME[k]}</div>"
            f"<div class='z' style='color:{color}'>{label}</div><div class='p'>{fmt_p(p)}</div>"
            f"{zone_bar_html(p, bundle['cuts'])}<div class='f'>{note}</div></div>")


def render_result(bundles, probs: dict):
    """Komunikat + 3 karty (po jednej na horyzont)."""
    zi = {k: cl.zone_index(probs[k], bundles[k]["cuts"]) for k in HORIZON_KEYS}
    n_alarm, top = sum(i >= 2 for i in zi.values()), max(zi.values())
    if n_alarm == 3:
        msg, bg, bd = f"<b>Silny sygnał ostrzegawczy.</b> Wszystkie 3 modele wskazują strefę WYSOKIE lub wyższą (najwyższa: {ZONE_NAMES[top]}).", "#fdecec", "#f3c0c0"
    elif n_alarm:
        msg, bg, bd = f"<b>Sygnał ostrzegawczy.</b> {n_alarm} z 3 modeli wskazuje strefę WYSOKIE lub wyższą (najwyższa: {ZONE_NAMES[top]}).", "#fff4e0", "#f1d9a6"
    elif top == 1:
        msg, bg, bd = "<b>Bez alarmu, ale ryzyko podwyższone</b> w co najmniej jednym horyzoncie – warto obserwować płynność i zadłużenie.", "#fbf6e3", "#eadfae"
    else:
        msg, bg, bd = "<b>Brak sygnału zagrożenia.</b> Żaden z 3 modeli nie wskazuje strefy powyżej NISKIEJ.", "#e9f7ef", "#bfe3cd"
    st.markdown(f"<div class='banner' style='background:{bg};border-color:{bd}'>{msg}</div>", unsafe_allow_html=True)
    cols = st.columns(3, gap="medium")
    for col, k in zip(cols, HORIZON_KEYS):
        col.markdown(result_card(bundles[k], k, probs[k]), unsafe_allow_html=True)


def style_fig(fig, height):
    fig.update_layout(template="plotly_white", height=height, font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=INK),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=8, r=8, t=36, b=8))
    return fig


def impact_chart(delta: pd.Series, title: str):
    """Słupki: wpływ każdego wskaźnika (p.p.); dodatni = podnosi ryzyko."""
    s = (delta * 100).sort_values()
    colors = ["#d64545" if v > 0 else "#2e9e5b" for v in s.values]
    labels = [f"{INDICATORS[f]['short']}" for f in s.index]
    fig = go.Figure(go.Bar(x=s.values, y=labels, orientation="h", marker_color=colors, text=[f"{v:+.1f}" for v in s.values],
                           textposition="outside", hovertemplate="%{y}: %{x:+.2f} p.p.<extra></extra>"))
    pad = max(1.0, float(np.abs(s.values).max()) * 0.25)
    fig.update_layout(title=dict(text=title, font=dict(size=13)), xaxis=dict(title="wpływ na ryzyko (p.p.)", zeroline=True, zerolinecolor="#94a3b8",
                      range=[min(0, s.min()) - pad, max(0, s.max()) + pad]), yaxis=dict(automargin=True), showlegend=False)
    return style_fig(fig, 440)

needed = [cl.HERE / "modele" / h["file"] for h in HORIZONS.values()] + [cl.HERE / "dane" / "kalibracja.json", cl.HERE / "dane" / "referencja.json"]
missing_files = [f for f in needed if not f.exists()]
if missing_files:
    st.error("Brak plików: " + ", ".join(f.name for f in missing_files) +
             ". Modele muszą być w `modele/`, a `dane/kalibracja.json` i `dane/referencja.json` tworzy `python analiza_modeli.py`.")
    st.stop()
try:
    bundles = load_models()
except Exception as e:
    st.error("Nie udało się wczytać modeli. Najczęstsza przyczyna: inna wersja `scikit-learn` niż ta, w której modele zapisano (1.9.1).")
    st.code(f"{type(e).__name__}: {e}")
    st.markdown("**Rozwiązanie:** `python -m pip install scikit-learn==1.9.1`.")
    st.stop()
ref = cl.load_reference()
typ = cl.typical_firm(ref)

st.markdown(
    "<div class='site'>"
    "<div class='nav'><div class='in'><div class='logo'>Ryzyko<span>Bankructwa</span></div>"
    "<div class='links'><div class='on'>Ocena firmy</div></div></div></div>"
    "<div class='hero'><div class='in'>"
    "<div class='eyebrow'>Analiza kondycji finansowej</div>"
    "<h1 class='ttl'>Ocena ryzyka bankructwa firmy</h1>"
    "<p class='lead'>Wprowadź dane z bilansu i rachunku zysków i strat, a aplikacja wyliczy wskaźniki finansowe "
    "i oszacuje ryzyko upadłości w horyzoncie 1, 2 i 3 lat.</p>"
    "<div class='stats'>"
    "<div class='stat'><div class='n'>3</div><div class='l'>modele predykcyjne</div></div>"
    "<div class='stat'><div class='n'>13</div><div class='l'>wskaźników finansowych</div></div>"
    "<div class='stat'><div class='n'>1, 2, 3 lata</div><div class='l'>horyzont oceny</div></div>"
    "<div class='stat'><div class='n'>UCI</div><div class='l'>Polish Companies Bankruptcy</div></div>"
    "</div></div></div></div>",
    unsafe_allow_html=True)

with st.container():
    section("Dane finansowe", "Jedna kolumna na rok, ostatnia kolumna to rok oceniany. Zysk brutto z 3 lat liczy się sam, gdy w tabeli są 3 kolejne lata.")
    c1, c2, c3, c4 = st.columns([1, 1, 1.5, 1])
    last_year = c1.number_input("Ostatni rok", 2000, 2100, 2025, step=1)
    n_years = c2.slider("Liczba lat", 1, 5, 4)
    example = c3.selectbox("Dane startowe", EXAMPLE_KINDS, index=0)
    unit = c4.selectbox("Jednostka kwot", list(UNIT_FACTORS), index=0)

    df_show = cl.example_data(example, n_years, int(last_year))
    df_show.index = [RAW_LABELS[k] for k in df_show.index]
    edited = st.data_editor(df_show, key=f"editor_{example}_{n_years}_{last_year}", width="stretch", height=35 * 18 + 6)
    raw = edited.copy()
    raw.index = RAW_KEYS

    ind_df = cl.indicators_table(raw, unit)
    probs_df = cl.predict_all(bundles, ind_df)
    last = ind_df.index[-1]
    last_col = str(last)
    row = ind_df.loc[last]

    section(f"Ocena dla roku {last}")
    for level, msg in cl.check_raw({k: (float(raw.loc[k, last_col]) if pd.notna(raw.loc[k, last_col]) else np.nan) for k in RAW_KEYS}):
        (st.error if level == "error" else st.warning)(msg)
    odd = cl.out_of_range(ref, row)
    if odd:
        st.warning("Nietypowe wartości wskaźników (poza 1.–99. percentylem danych): " + ", ".join(f"{f} = {row[f]:.3g}" for f in odd) +
                   ". Wynik jest mniej wiarygodny.")
    missing = [f for f in FEATURES if pd.isna(row[f])]
    if len(missing) > MAX_MISSING:
        st.error("Za mało danych do oceny. Nie da się obliczyć: " + ", ".join(f"{INDICATORS[f]['short']}" for f in missing) +
                 f". Dopuszczalny brak to najwyżej {MAX_MISSING} z 13 wskaźników.")
    else:
        other_missing = [f for f in missing if f != "X24"]
        if other_missing:
            st.warning("Nie da się obliczyć: " + ", ".join(INDICATORS[f]["short"] for f in other_missing) + ". Wynik jest mniej pewny.")
        if "X24" in missing and not pd.isna(row.drop("X24")).any():
            n24 = bundles["5year"]["info"]["missing"]["X24"]
            st.info(f"Brak zysku z 3 lat (X24). W danych (baza 1-roczna) wśród {n24['n_missing']} firm bez X24 było {n24['bankrupt_among_missing']} bankrutów, "
                    "więc **wynik może być zaniżony**. Dodaj lata do tabeli albo wpisz sumę w ostatnim wierszu.")
        p_last = {k: float(probs_df.loc[last, k]) for k in HORIZON_KEYS}
        render_result(bundles, p_last)
        st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
        st.caption("Każdy horyzont to osobny model (uczony na osobnej bazie firm), więc wyniki dla 1, 2 i 3 lat nie muszą rosnąć. "
                   "Pod paskiem: progi stref danego modelu. Prawdopodobieństwa dotyczą próby uczącej, w której bankruci stanowili od 4,7% do 7,0% firm; nie muszą odpowiadać udziałowi bankructw w populacji.")

        section("Dlaczego taki wynik?")
        hsel = st.radio("Horyzont", HORIZON_KEYS, horizontal=True, format_func=lambda k: H_NAME[k], key="why_h", label_visibility="collapsed")
        drv = cl.drivers_table(bundles[hsel], row, ref)
        up, down = drv[drv.wplyw_pp > 0.05].head(3), drv[drv.wplyw_pp < -0.05].tail(3).iloc[::-1]

        def drv_html(df, empty):
            if df.empty:
                return f"<div class='drv m'>{empty}</div>"
            return "".join(f"<div class='drv'><span class='d' style='color:{'#d64545' if r.wplyw_pp > 0 else '#2e9e5b'}'>{r.wplyw_pp:+.1f} p.p.</span>"
                           f"<span class='n'>{r.nazwa}</span><br><span class='m'>Twoja firma: {r.wartosc:.3g} · zdrowe firmy: {r.mediana_zdrowych:.3g} · bankruci: {r.mediana_bankrutow:.3g}</span></div>"
                           for r in df.itertuples())
        d1, d2 = st.columns(2, gap="large")
        d1.markdown("<div class='sub' style='margin:0'>Najmocniej podnoszą ryzyko</div>" + drv_html(up, "Nic nie podnosi ryzyka względem firmy typowej."), unsafe_allow_html=True)
        d2.markdown("<div class='sub' style='margin:0'>Najmocniej obniżają ryzyko</div>" + drv_html(down, "Nic nie obniża ryzyka względem firmy typowej."), unsafe_allow_html=True)
        st.markdown("<div style='height:.7rem'></div>", unsafe_allow_html=True)
        with st.expander("Wpływ wszystkich wskaźników"):
            st.plotly_chart(impact_chart(drv.set_index("wskaznik")["wplyw_pp"] / 100, f"Zmiana ryzyka, gdyby wskaźnik miał wartość typową (horyzont {H_NAME[hsel]})"),
                            width="stretch", config={"displayModeBar": False})
            st.caption("Analiza „po jednym wskaźniku” – wpływy mogą się nie sumować. Opisuje, co widzi model, a nie przyczynowość.")

        with st.expander("Co mogłoby poprawić wynik? (scenariusz „co jeśli”)"):
            st.caption(f"Zmień dane roku {last} (kwoty w jednostce: {unit}).")
            s1, s2, s3, s4 = st.columns(4)
            stp = UNIT_STEP[unit]
            w_cap = s1.number_input("Dokapitalizowanie", 0.0, value=0.0, step=stp, help="Wkład właścicieli: rośnie gotówka i aktywa.")
            w_pay = s2.number_input("Spłata zob. krótkoterm.", 0.0, value=0.0, step=stp, help="Z gotówki: maleją gotówka, aktywa i zobowiązania.")
            w_ref = s3.number_input("Refinansowanie na długoterm.", 0.0, value=0.0, step=stp, help="Część zobowiązań krótkoterminowych staje się długoterminowa.")
            w_cost = s4.slider("Cięcie kosztów oper. (%)", 0, 30, 0, help="Przychody bez zmian; zysk rośnie o oszczędność (po CIT 19%).")
            if any([w_cap, w_pay, w_ref, w_cost]):
                ind2 = cl.indicators_table(cl.apply_scenario(raw, last_col, w_cap, w_pay, w_ref, w_cost), unit)
                p2 = {k: float(cl.predict_proba(bundles[k], ind2.loc[[last]])[0]) for k in HORIZON_KEYS}
                cc = st.columns(3)
                for col, k in zip(cc, HORIZON_KEYS):
                    col.metric(f"Horyzont {H_NAME[k]}", f"{fmt_p(p2[k])} · {cl.risk_label(p2[k], bundles[k])[0].lower()}",
                               delta=f"{(p2[k] - p_last[k]) * 100:+.1f} p.p.", delta_color="inverse")
                st.caption("Uproszczona symulacja działania modelu (jeden rok, CIT 19%), a nie rekomendacja finansowa.")

        with st.expander("Wskaźniki i ryzyko w poszczególnych latach"):
            t1 = ind_df.T.copy()
            t1.columns = [str(c) for c in t1.columns]
            t1.insert(0, "Wskaźnik", [INDICATORS[f]["name"] for f in t1.index])
            st.dataframe(t1.round(3), width="stretch")
            shown = probs_df.copy()
            shown.columns = [f"Ryzyko, {H_NAME[c]}" for c in shown.columns]
            st.dataframe(shown.style.format(lambda v: fmt_p(v) if pd.notna(v) else "–"), width="stretch")
            ren = {c: f"ryzyko_{HORIZONS[c]['years']}" for c in probs_df.columns}
            st.download_button("Pobierz CSV", pd.concat([ind_df.round(4), probs_df.rename(columns=ren).round(4)], axis=1).to_csv(index_label="rok").encode("utf-8-sig"),
                               file_name="wyniki_ryzyko_bankructwa.csv", mime="text/csv")
