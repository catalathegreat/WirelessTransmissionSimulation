"""Enkazda Bağlantı Projesi: Afet Koşullarında Temassız Enerji ve Veri Bağlantısı Simülatörü."""

from dataclasses import replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import fizik as fz
import hipotez as hp
from sahne import RENK, sahne_figuru

st.set_page_config(page_title="Enkazda Bağlantı Projesi", page_icon="🧲", layout="wide")
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;500&family=Barlow+Condensed:wght@600;700&display=swap');
html, body, [class*="css"] { font-family: 'Barlow', sans-serif; }
h1, h2, h3 { font-family: 'Barlow Condensed', sans-serif; letter-spacing: .01em; }
h1 { font-size: 2.6rem !important; margin-bottom: 0; }
.alt { color: #a39887; margin: 0 0 1.2rem 0; max-width: 60rem; }
[data-testid="stMetricValue"] { font-family: 'Barlow Condensed', sans-serif; font-size: 2rem; }
.hk { background:#1d2125; border-left:6px solid; border-radius:6px; padding:14px 18px; margin:18px 0 6px 0; }
.hk p { margin:.35rem 0 0 0; }
.hk .alt2 { color:#a39887; font-size:.92rem; }
.hk .olc { color:#f2efe8; }
.rozet { padding:2px 10px; border-radius:999px; font-size:.85rem; font-weight:500; margin-right:8px; }
.ozet { background:#1d2125; border-radius:8px; padding:16px 20px; margin:14px 0 4px 0; }
.ozet .buyuk { font-family:'Barlow Condensed',sans-serif; font-size:3rem; font-weight:700; margin-right:12px; }
.chip { display:inline-block; padding:4px 14px; margin:10px 8px 0 0; border-radius:6px; font-weight:600; }
</style>""",
    unsafe_allow_html=True,
)

GRAF = dict(
    paper_bgcolor="#14171a",
    plot_bgcolor="#1a1d21",
    font=dict(color="#c9c2b4"),
    margin=dict(l=50, r=20, t=30, b=40),
)
DURUM_RENK = [
    [0, RENK[0]],
    [0.33, RENK[0]],
    [0.34, RENK[1]],
    [0.66, RENK[1]],
    [0.67, RENK[2]],
    [1, RENK[2]],
]


def sistem_kur(ra, rn, sa, sn, f_khz, akim):
    return fz.Sistem(fz.Bobin(ra / 100, rn), fz.Bobin(sa / 100, sn), f_khz * 1e3, akim)


@st.cache_data(show_spinner="Simülasyon hesaplanıyor…")
def calistir(sen, sis_arg, tohum, sure, egim):
    sis = sistem_kur(*sis_arg)
    yor = fz.yorunge(sen, sure, 0.1, tohum, egim)
    ts = fz.zaman_serisi(sis, sen, yor)
    return yor, ts, fz.ozet(ts, sis)


@st.cache_data(show_spinner="Senaryolar karşılaştırılıyor…")
def karsilastir(sis_arg, tohum, sure, egim):
    sis = sistem_kur(*sis_arg)
    return fz.senaryo_karsilastir(sis, lambda s: fz.yorunge(s, sure, 0.1, tohum, egim))


@st.cache_data(show_spinner="Monte Carlo koşuluyor…")
def mc(sen, sis_arg, n, sure, egim):
    return fz.monte_carlo(sistem_kur(*sis_arg), sen, n, sure, egim)


@st.cache_data(show_spinner="Harita hesaplanıyor…")
def harita(sen, sis_arg, eksen):
    return fz.harita(sistem_kur(*sis_arg), sen, eksen)


@st.cache_data(show_spinner="Hipotezler sınanıyor…")
def hipotezler(sen, sis_arg, n, sure, egim):
    return hp.tumunu_sina(sistem_kur(*sis_arg), sen, n, sure, egim)


def hipotez_grafigi(r):
    v, f = r.veri, go.Figure()
    if r.kod == "H1":
        f.add_trace(
            go.Scatter(
                x=100 * v["d"],
                y=np.maximum(v["ber"], 1e-12),
                line=dict(color="#c9c2b4", width=3),
            )
        )
        if v.get("d1") is not None and v.get("d2") is not None:
            f.add_vrect(
                x0=100 * v["d1"],
                x1=100 * v["d2"],
                fillcolor=RENK[1],
                opacity=0.25,
                line_width=0,
                annotation_text="geçiş bandı",
                annotation_position="top left",
            )
        f.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"))
        f.add_hline(y=fz.BER_RISKLI, line=dict(color=RENK[2], dash="dash"))
        f.update_yaxes(type="log", range=[-12, 0], title="Bit hata oranı")
        f.update_xaxes(title="Uzaklık (cm)", range=[0, 160])
    elif r.kod == "H2":
        f = make_subplots(rows=1, cols=2, subplot_titles=("Eğim", "Yanal kayma"))
        f.add_trace(
            go.Scatter(
                x=v["egim"],
                y=100 * v["menzil_e"],
                mode="lines+markers",
                line=dict(color="#c47a3d", width=3),
            ),
            1,
            1,
        )
        f.add_trace(
            go.Scatter(
                x=100 * v["kayma"],
                y=100 * v["menzil_k"],
                mode="lines+markers",
                line=dict(color="#7d8b99", width=3),
            ),
            1,
            2,
        )
        f.update_xaxes(title_text="Eğim (°)", row=1, col=1)
        f.update_xaxes(title_text="Kayma (cm)", row=1, col=2)
        f.update_yaxes(title_text="Menzil (cm)", rangemode="tozero")
    elif r.kod == "H3":
        sira = sorted(v["menzil"], key=v["menzil"].get, reverse=True)
        f.add_trace(
            go.Bar(
                x=sira,
                y=[100 * v["menzil"][a] for a in sira],
                marker_color=["#7d8b99", "#3f7fb5", "#d6453d", "#c47a3d"],
                text=[f"{100 * v['menzil'][a]:.0f}" for a in sira],
                textposition="outside",
            )
        )
        f.update_yaxes(title="Maks. güvenilir menzil (cm)", rangemode="tozero")
    elif r.kod == "H4":
        for (sg, snr), renk in zip(
            v["egriler"].items(), ("#3f7fb5", "#3fb59b", "#d6453d")
        ):
            f.add_trace(
                go.Scatter(
                    x=v["f"] / 1e3,
                    y=snr,
                    name=f"σ = {sg} S/m",
                    line=dict(color=renk, width=3),
                )
            )
            i = int(np.argmax(snr))
            f.add_trace(
                go.Scatter(
                    x=[v["f"][i] / 1e3],
                    y=[snr[i]],
                    mode="markers",
                    showlegend=False,
                    marker=dict(
                        size=12, color=renk, line=dict(color="#f2efe8", width=2)
                    ),
                )
            )
        f.update_xaxes(type="log", title="Frekans (kHz)")
        f.update_yaxes(title="SNR (dB), 0,5 m")
        f.update_layout(showlegend=True)
    else:
        k = np.arange(len(v["temel"]))
        f.add_trace(
            go.Scatter(
                x=np.repeat(k, 3),
                y=np.ravel(np.c_[v["temel"], v["adapt"], np.full(len(k), np.nan)]),
                mode="lines",
                line=dict(color="#6b6258", width=2),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        f.add_trace(
            go.Scatter(
                x=k,
                y=v["temel"],
                mode="markers",
                name="Sabit rota",
                marker=dict(size=11, color=RENK[2]),
            )
        )
        f.add_trace(
            go.Scatter(
                x=k,
                y=v["adapt"],
                mode="markers",
                name="Sinyale duyarlı rota",
                marker=dict(size=11, color=RENK[0]),
            )
        )
        f.update_xaxes(title="Koşu")
        f.update_yaxes(title="Güvenilir süre (%)")
        f.update_layout(showlegend=True)
    f.update_layout(height=340, **GRAF)
    return f


def kesinti_bantlari(fig, t, durum):
    degisim = np.flatnonzero(np.diff(durum)) + 1
    sinirlar = np.r_[0, degisim, len(t) - 1]
    for a, b in zip(sinirlar[:-1], sinirlar[1:]):
        fig.add_vrect(
            x0=t[a],
            x1=t[b],
            fillcolor=RENK[int(durum[a])],
            opacity=0.10,
            line_width=0,
            row="all",
            col=1,
        )


# ------------------------------------------------------------------ kenar çubuğu
st.title("Enkazda Bağlantı Projesi")
st.markdown(
    "<p class='alt'>Enkaz altındaki bir sensörle arama robotu arasındaki temassız bağlantının, "
    "afet koşullarında hangi noktaya kadar güvenilir kaldığının fizik tabanlı simülasyonu.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Afet senaryosu")
    ad = st.selectbox("Senaryo", list(fz.SENARYOLAR), index=1)
    taban = fz.SENARYOLAR[ad]
    st.caption(taban.aciklama)
    with st.expander("Bozulma faktörleri", expanded=False):
        metal = st.slider(
            "Metal / donatı yoğunluğu", 0.0, 1.0, taban.metal, 0.05, key=f"m{ad}"
        )
        sigma = st.slider(
            "Ortam iletkenliği (S/m)", 0.0, 2.0, taban.iletkenlik, 0.01, key=f"s{ad}"
        )
        sic = st.slider("Sıcaklık (°C)", -10, 250, int(taban.sicaklik), key=f"t{ad}")
        kons = st.slider(
            "Konum titreşimi (cm)", 0.0, 4.0, taban.konum_sapma * 100, 0.1, key=f"k{ad}"
        )
        acis = st.slider(
            "Eğim titreşimi (°)", 0.0, 15.0, taban.aci_sapma, 0.5, key=f"a{ad}"
        )
        emi = st.slider(
            "Elektromanyetik gürültü (mV)",
            0.0,
            10.0,
            taban.emi * 1e3,
            0.1,
            key=f"e{ad}",
        )
        artci = st.slider("Artçı sarsıntı sayısı", 0, 5, taban.artci, key=f"r{ad}")
    sen = replace(
        taban,
        metal=metal,
        iletkenlik=sigma,
        sicaklik=float(sic),
        konum_sapma=kons / 100,
        aci_sapma=acis,
        emi=emi / 1e3,
        artci=artci,
    )

    st.header("Donanım")
    with st.expander("Bobinler ve sürücü", expanded=False):
        ra = st.slider("Robot bobin yarıçapı (cm)", 4.0, 15.0, 8.0, 0.5)
        rn = st.slider("Robot bobin sarım sayısı", 5, 60, 20)
        sa = st.slider("Sensör bobin yarıçapı (cm)", 1.0, 6.0, 3.0, 0.5)
        sn = st.slider("Sensör bobin sarım sayısı", 5, 80, 30)
        f_khz = st.slider("Frekans (kHz)", 10, 500, 100, 10)
        akim = st.slider("Verici akımı (A, rms)", 0.1, 2.0, 0.5, 0.1)
    st.header("Görev")
    sure = st.slider("Süre (s)", 30, 120, 60, 5)
    egim = st.slider("Sensörün eğimi (°)", 0, 80, 20, 5)
    tohum = st.number_input("Rastgelelik tohumu", 0, 999, 0)

sis_arg = (ra, rn, sa, sn, f_khz, akim)
sis = sistem_kur(*sis_arg)
yor, ts, o = calistir(sen, sis_arg, int(tohum), float(sure), float(egim))

c = st.columns(5)
c[0].metric("Güvenilir süre", f"%{o['guvenilir_yuzde']:.0f}")
c[1].metric(
    "İlk bağlantı",
    "yok" if o["ilk_baglanti_s"] is None else f"{o['ilk_baglanti_s']:.1f} s",
)
c[2].metric(
    "Bağlantıdan sonra ilk kesinti",
    "yok" if o["ilk_kesinti_s"] is None else f"{o['ilk_kesinti_s']:.1f} s",
)
c[3].metric("En uzun kesinti", f"{o['en_uzun_kesinti_s']:.1f} s")
c[4].metric("Sensöre aktarılan enerji", f"{o['enerji_mj']:.0f} mJ")

t1, t2, t3, t4, t5, t6 = st.tabs(
    [
        "Saha animasyonu",
        "Zaman serisi",
        "Güvenilirlik haritaları",
        "Senaryo karşılaştırması",
        "Hipotez testleri",
        "Teori ve doğrulama",
    ]
)

# ------------------------------------------------------------------ saha
with t1:
    st.plotly_chart(sahne_figuru(sis, sen, yor, ts), width="stretch")
    st.caption(
        "Zemin yarı saydamdır; gömülü sensör bobini görünür. Manyetik alan çizgileri ve bağlantı "
        "çizgisi güvenli (yeşil), riskli (sarı) ve kopuk (kırmızı) durumuna göre renklenir. "
        "Kareleri Oynat düğmesiyle akıtın ya da kaydırıcıyla gezin."
    )

# ------------------------------------------------------------------ zaman serisi
with t2:
    t = ts["t"]
    f = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        subplot_titles=(
            "Sensöre uzaklık ve yanal sapma (cm)",
            "Bobin ekseni arası açı (°)",
            "Güç aktarım verimi (%)",
            "Bit hata oranı",
        ),
    )
    f.add_trace(
        go.Scatter(x=t, y=100 * ts["d"], name="Uzaklık", line=dict(color="#c9c2b4")),
        1,
        1,
    )
    f.add_trace(
        go.Scatter(
            x=t,
            y=100 * ts["yanal"],
            name="Yanal",
            line=dict(color="#7d8b99", dash="dot"),
        ),
        1,
        1,
    )
    f.add_trace(
        go.Scatter(x=t, y=ts["aci"], name="Açı", line=dict(color="#c47a3d")), 2, 1
    )
    f.add_trace(
        go.Scatter(x=t, y=100 * ts["verim"], name="Verim", line=dict(color="#3fb59b")),
        3,
        1,
    )
    f.add_trace(
        go.Scatter(
            x=t, y=np.maximum(ts["ber"], 1e-12), name="BER", line=dict(color="#d6453d")
        ),
        4,
        1,
    )
    f.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"), row=4, col=1)
    f.add_hline(y=fz.BER_RISKLI, line=dict(color=RENK[2], dash="dash"), row=4, col=1)
    f.update_yaxes(type="log", row=3, col=1)
    f.update_yaxes(type="log", row=4, col=1, range=[-12, 0])
    kesinti_bantlari(f, t, ts["durum"])
    f.update_xaxes(title_text="Zaman (s)", row=4, col=1)
    f.update_layout(height=760, showlegend=False, **GRAF)
    st.plotly_chart(f, width="stretch")
    st.caption(
        "Arka plan şeridi anlık durumu gösterir. Güvenli: BER ≤ 10⁻⁴ ve alınan güç sensörün "
        "gereksinimini karşılıyor. Kopuk: BER > 10⁻². Kablo hiç kopmadığı halde bağlantı kırmızıya dönebilir."
    )

# ------------------------------------------------------------------ haritalar
with t3:
    sol, sag = st.columns(2)
    for kol, eksen, baslik, etiket in (
        (sol, "aci", "Mesafe – eğim", "Robot eğimi (°)"),
        (sag, "kayma", "Mesafe – yanal kayma", "Yanal kayma (m)"),
    ):
        d, y, s = harita(sen, sis_arg, eksen)
        h = go.Figure(
            go.Heatmap(
                x=100 * d,
                y=y,
                z=s["durum"],
                zmin=0,
                zmax=2,
                colorscale=DURUM_RENK,
                showscale=False,
                hovertemplate="d=%{x:.0f} cm<br>%{y:.2f}<extra></extra>",
            )
        )
        h.add_trace(
            go.Contour(
                x=100 * d,
                y=y,
                z=100 * s["verim"],
                showscale=False,
                contours=dict(coloring="none", showlabels=True, start=1, end=1, size=1),
                line=dict(color="#f2efe8", width=1),
                hoverinfo="skip",
            )
        )
        h.update_layout(
            title=baslik,
            xaxis_title="Uzaklık (cm)",
            yaxis_title=etiket,
            height=430,
            **GRAF,
        )
        kol.plotly_chart(h, width="stretch")
    b = go.Figure()
    mes = np.linspace(0.05, 1.2, 80)
    for e in (0, 30, 60, 80):
        r = fz.eksenel_tarama(sis, sen, mes, egim=e)
        b.add_trace(
            go.Scatter(x=100 * mes, y=np.maximum(r["ber"], 1e-12), name=f"{e}° eğim")
        )
    b.add_hline(y=fz.BER_GUVENLI, line=dict(color=RENK[0], dash="dash"))
    b.add_hline(y=fz.BER_RISKLI, line=dict(color=RENK[2], dash="dash"))
    b.update_yaxes(type="log", range=[-12, 0], title="Bit hata oranı")
    b.update_layout(
        title="Eğime göre BER – uzaklık eğrileri",
        xaxis_title="Uzaklık (cm)",
        height=380,
        **GRAF,
    )
    st.plotly_chart(b, width="stretch")
    st.caption(
        "Beyaz çizgi verimin %1 seviyesidir. Haritalar sensör eksenindeki robotu varsayar; "
        "eğim ve kayma bağlantı alanını daraltır."
    )

# ------------------------------------------------------------------ karşılaştırma
with t4:
    tablo = karsilastir(sis_arg, int(tohum), float(sure), float(egim))
    st.dataframe(tablo, width="stretch", hide_index=True)
    bar = go.Figure(
        go.Bar(
            x=[r["Senaryo"] for r in tablo],
            y=[r["Maks. menzil (cm)"] for r in tablo],
            marker_color=["#7d8b99", "#c47a3d", "#3f7fb5", "#d6453d"],
        )
    )
    bar.update_layout(
        title="Eksen üstü maksimum güvenilir menzil (cm)", height=340, **GRAF
    )
    st.plotly_chart(bar, width="stretch")

    n_kosu = st.slider("Monte Carlo koşu sayısı", 5, 60, 20, 5)
    yuzde, enerji = mc(sen, sis_arg, n_kosu, float(sure), float(egim))
    hist = go.Figure(go.Histogram(x=yuzde, nbinsx=12, marker_color=RENK[0]))
    hist.update_layout(
        title=f"{ad}: güvenilir süre dağılımı (ortalama %{yuzde.mean():.1f} ± {yuzde.std():.1f})",
        xaxis_title="Güvenilir süre (%)",
        yaxis_title="Koşu",
        height=340,
        **GRAF,
    )
    st.plotly_chart(hist, width="stretch")
    st.caption(
        "Her koşuda titreşim ve artçı sarsıntı zamanları rastgele değişir; rota ve sensör aynı kalır."
    )

# ------------------------------------------------------------------ hipotezler
with t6:
    st.markdown(
        "<div class='hk' style='border-color:#c47a3d'><b>Araştırma sorusu</b><br>"
        "Kablo hiç kopmadan, enkaz altındaki sensörle robot arasındaki temassız bağlantı hangi uzaklık, eğim ve "
        "kayma değerlerine kadar güvenilir kalır, afet bozulmaları bu sınırı nasıl değiştirir?</div>",
        unsafe_allow_html=True,
    )
    n_h = st.slider("H5 için Monte Carlo koşu sayısı", 5, 30, 10, 5)
    sonuclar = hipotezler(sen, sis_arg, n_h, float(sure), float(egim))
    desteklenen = sum(r.destek for r in sonuclar)
    chip = "".join(
        f"<span class='chip' style='background:{RENK[0] if r.destek else RENK[2]};"
        f"color:{'#10201c' if r.destek else '#fff'}'>{r.kod}</span>"
        for r in sonuclar
    )
    st.markdown(
        f"<div class='ozet'><span class='buyuk'>{desteklenen} / {len(sonuclar)}</span>"
        f"<span> hipotez simülasyonla desteklendi</span><div>{chip}</div></div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Sınama senaryosu: {ad}. Sonuçlar sol çubuktaki parametrelerle yeniden hesaplanır."
    )
    for r in sonuclar:
        renk = RENK[0] if r.destek else RENK[2]
        etiket = "Destekleniyor" if r.destek else "Reddedildi"
        st.markdown(
            f"<div class='hk' style='border-color:{renk}'><span class='rozet' style='background:{renk};"
            f"color:{'#10201c' if r.destek else '#fff'}'>{etiket}</span> <b>{r.kod} · {r.baslik}</b>"
            f"<p>{r.hipotez}</p><p class='alt2'>Ölçüt: {r.olcut}</p><p class='olc'>{r.olculen}</p></div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(hipotez_grafigi(r), width="stretch")
    if desteklenen < len(sonuclar):
        st.info(
            "Reddedilen hipotez başarısızlık değildir: modelin hangi koşulda beklenen davranışı vermediğini "
            "gösterir ve raporun Tartışma bölümünde yorumlanmalıdır."
        )
    st.download_button(
        "Hipotez raporunu indir (.md)",
        hp.rapor_metni(sonuclar, ad),
        f"hipotez_raporu_{ad}.md",
    )

# ------------------------------------------------------------------ teori
with t5:
    st.markdown("#### Model")
    st.markdown(
        "Bobin çifti, **Neumann integrali** ile sayısal olarak çözülür. Mesafe, yanal kayma ve eğim "
        "ayrı formüllerle değil, tek geometrik hesapla birlikte gelir."
    )
    st.latex(
        r"M=\frac{\mu_0 N_1 N_2}{4\pi}\oint\!\oint\frac{d\mathbf{l}_1\cdot d\mathbf{l}_2}{|\mathbf{r}_1-\mathbf{r}_2|}"
        r"\qquad k=\frac{M}{\sqrt{L_1L_2}}"
    )
    st.latex(r"\eta=\frac{k^2Q_1Q_2}{\left(1+\sqrt{1+k^2Q_1Q_2}\right)^2}")
    st.latex(
        r"\mathrm{SNR}=\frac{(\omega M I_{tx})^2}{4k_BTR_2B+V_{emi}^2},\qquad "
        r"\mathrm{BER}=\tfrac12\,\mathrm{erfc}\!\left(\sqrt{\mathrm{SNR}/2}\right)"
    )
    st.markdown("#### Afet etkilerinin modele girişi")
    st.markdown(
        "- **Metal ve donatı:** Q çarpanı `1/(1+3m)` ve kuplaj çarpanı `1−0,35m`. Katsayılar ampirik varsayımdır; "
        "prototip ölçümüyle kalibre edilmelidir.\n"
        "- **Islak ortam:** alan `exp(−d/δ)` ile sönümlenir, `δ=√(2/ωμ₀σ)`. 100 kHz'de çamurda δ metre mertebesindedir, "
        "bu yüzden etki küçüktür; frekans arttıkça büyür.\n"
        "- **Sıcaklık:** bakır direnci `ρ(T)=ρ₂₀(1+0,00393(T−20))` ile artar, Q düşer; termal gürültü de artar.\n"
        "- **Titreşim ve artçı sarsıntı:** konum ve eğim, Ornstein–Uhlenbeck süreci olarak gezer; artçı anlarında genlik 4 kata çıkar.\n"
        "- **Elektromanyetik gürültü:** alıcı gürültü tabanına eklenir.\n"
        "- **Toz:** manyetik alanı kHz bandında ölçülebilir ölçüde etkilemediği için modele alınmadı."
    )
    st.markdown("#### Doğrulama")
    dd = np.linspace(0.12, 1.2, 40)
    sifir = fz.SENARYOLAR["Referans"]
    r = fz.eksenel_tarama(sis, sifir, dd)
    m_say = r["k"] * np.sqrt(sis.robot.induktans * sis.sensor.induktans)
    a, b2 = sis.robot.yaricap, sis.sensor.yaricap
    m_dip = fz.MU0 * np.pi * a**2 * b2**2 / (2 * dd**3) * sis.robot.tur * sis.sensor.tur
    v = go.Figure()
    v.add_trace(go.Scatter(x=100 * dd, y=m_say * 1e9, name="Neumann (sayısal)"))
    v.add_trace(
        go.Scatter(
            x=100 * dd, y=m_dip * 1e9, name="Dipol yaklaşımı", line=dict(dash="dash")
        )
    )
    v.update_yaxes(type="log", title="M (nH)")
    v.update_layout(xaxis_title="Uzaklık (cm)", height=360, **GRAF)
    st.plotly_chart(v, width="stretch")
    st.caption(
        "Uzak alanda iki eğri üst üste biner ve M ∝ 1/d³ davranışı görülür. Yakın alanda dipol yaklaşımı "
        "sapar, sayısal çözüm doğru değeri verir."
    )
    st.markdown("#### Sınırlamalar")
    st.markdown(
        "Model tek halkalı filaman bobin, kayıpsız ortam geometrisi ve ideal alıcı varsayar. "
        "Gerçek enkazın karmaşık metal dağılımı simüle edilmemiştir; metal ve gürültü katsayıları "
        "deneysel olarak ayarlanmalıdır."
    )
