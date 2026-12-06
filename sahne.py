"""Plotly ile 3B enkaz sahnesi ve robot animasyonu."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import fizik as fz

RENK = {fz.GUVENLI: "#3fb59b", fz.RISKLI: "#e0a526", fz.KOPUK: "#d6453d"}
YAZI = {fz.GUVENLI: "#10201c", fz.RISKLI: "#241b05", fz.KOPUK: "#ffffff"}
DURUM_SKALA = [
    [0, RENK[0]],
    [0.33, RENK[0]],
    [0.34, RENK[1]],
    [0.66, RENK[1]],
    [0.67, RENK[2]],
    [1, RENK[2]],
]
BAKIR = "#c47a3d"
IS_ISIGI = dict(ambient=0.42, diffuse=0.9, specular=0.55, roughness=0.35, fresnel=0.25)
ISIK = dict(x=1.5, y=-1.0, z=2.5)


def _torus(merkez, normal, R, r, nu=44, nv=10):
    e1, e2, n = fz._baz(np.asarray(normal, float))
    u, v = np.meshgrid(
        np.linspace(0, 2 * np.pi, nu, endpoint=False),
        np.linspace(0, 2 * np.pi, nv, endpoint=False),
        indexing="ij",
    )
    rad = R + r * np.cos(v)
    p = (
        merkez
        + rad[..., None] * (np.cos(u)[..., None] * e1 + np.sin(u)[..., None] * e2)
        + (r * np.sin(v))[..., None] * n
    )
    return p.reshape(-1, 3)


def _torus_yuzler(nu=44, nv=10):
    a, b, c, d = [], [], [], []
    for i in range(nu):
        for j in range(nv):
            p00 = i * nv + j
            p10 = ((i + 1) % nu) * nv + j
            p01 = i * nv + (j + 1) % nv
            p11 = ((i + 1) % nu) * nv + (j + 1) % nv
            a += [p00, p10]
            b += [p10, p11]
            c += [p01, p01]
    return a, b, c


_KUTU_YUZ = np.array(
    [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 4, 5],
        [0, 5, 1],
        [1, 5, 6],
        [1, 6, 2],
        [2, 6, 7],
        [2, 7, 3],
        [3, 7, 4],
        [3, 4, 0],
    ]
)


def _kutu(merkez, e1, e2, n, boyut):
    sx, sy, sz = np.asarray(boyut) / 2
    k = np.array(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        float,
    )
    return merkez + k[:, :1] * sx * e1 + k[:, 1:2] * sy * e2 + k[:, 2:] * sz * n


def _robot_govde(p, n, yon):
    h = yon - np.dot(yon, n) * n
    if np.linalg.norm(h) < 1e-6:
        h = np.array([1.0, 0.0, 0.0]) - n[0] * n
    e1 = h / np.linalg.norm(h)
    e2 = np.cross(n, e1)
    govde = _kutu(p + n * 0.075, e1, e2, n, (0.26, 0.16, 0.07))
    palet = [
        _kutu(p + n * 0.035 + e2 * s * 0.105, e1, e2, n, (0.30, 0.05, 0.07))
        for s in (-1, 1)
    ]
    kule = _kutu(p + n * 0.135, e1, e2, n, (0.10, 0.08, 0.05))
    return np.vstack([govde, *palet, kule])


_GOVDE_YUZ = np.vstack([_KUTU_YUZ + 8 * i for i in range(4)])
_GOVDE_RENK = np.array(
    [[230, 180, 34]] * 8 + [[44, 49, 54]] * 16 + [[154, 164, 173]] * 8
)


def _alan_cizgileri(p, n, a, aci=6, ls=(0.55, 1.0, 1.6)):
    e1, e2, n = fz._baz(np.asarray(n, float))
    th = np.linspace(0.18, np.pi - 0.18, 28)
    xs, ys, zs = [], [], []
    for l in ls:
        for ph in np.linspace(0, 2 * np.pi, aci, endpoint=False):
            r = l * 2.2 * a * np.sin(th) ** 2
            q = (
                (r * np.sin(th) * np.cos(ph))[:, None] * e1
                + (r * np.sin(th) * np.sin(ph))[:, None] * e2
                + (r * np.cos(th))[:, None] * n
                + p
            )
            xs += [*q[:, 0], np.nan]
            ys += [*q[:, 1], np.nan]
            zs += [*q[:, 2], np.nan]
    return xs, ys, zs


def _enkaz_parcalari(rng, adet=16):
    x, y, i, j, k, renk = [], [], [], [], [], []
    z, off = [], 0
    for _ in range(adet):
        c2 = rng.uniform(-0.9, 0.9, 2)
        if np.linalg.norm(c2) < 0.18:
            continue
        zc = fz.yuzey(*c2) + 0.012
        e1, e2, n = fz._baz(np.array([rng.normal(0, 0.35), rng.normal(0, 0.35), 1.0]))
        v = _kutu(
            np.array([*c2, zc]), e1, e2, n, rng.uniform(0.05, 0.14, 3) * [1.5, 1, 0.35]
        )
        x += [*v[:, 0]]
        y += [*v[:, 1]]
        z += [*v[:, 2]]
        i += list(_KUTU_YUZ[:, 0] + off)
        j += list(_KUTU_YUZ[:, 1] + off)
        k += list(_KUTU_YUZ[:, 2] + off)
        off += 8
    return go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        color="#8d8a84",
        flatshading=True,
        lighting=IS_ISIGI,
        lightposition=ISIK,
        hoverinfo="skip",
        name="Enkaz",
    )


def _donatilar(rng, adet=9):
    xs, ys, zs = [], [], []
    for _ in range(adet):
        c2 = rng.uniform(-0.8, 0.8, 2)
        d = rng.normal(size=2)
        d /= np.linalg.norm(d)
        for s in np.linspace(-0.13, 0.13, 3):
            q = c2 + d * s
            xs.append(q[0])
            ys.append(q[1])
            zs.append(fz.yuzey(*q) + 0.04 + 0.05 * abs(s))
        xs.append(np.nan)
        ys.append(np.nan)
        zs.append(np.nan)
    return go.Scatter3d(
        x=xs,
        y=ys,
        z=zs,
        mode="lines",
        line=dict(color="#7a4b2a", width=5),
        hoverinfo="skip",
        name="Donatı",
    )


def _hud(ts, t, i, dur):
    ber = ts["ber"][i]
    ber_s = "< 1e-12" if ber < 1e-12 else f"{ber:.0e}"
    return dict(
        xref="paper",
        yref="paper",
        x=0.005,
        y=0.985,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        bgcolor=RENK[dur],
        bordercolor="#14171a",
        borderpad=9,
        font=dict(family="Barlow, sans-serif", size=15, color=YAZI[dur]),
        text=(
            f"<b>{fz.DURUM_ADI[dur]}</b><br>"
            f"t = {t[i]:.1f} s | uzaklık = {100 * ts['d'][i]:.1f} cm | açı = {ts['aci'][i]:.0f}°<br>"
            f"verim = %{100 * ts['verim'][i]:.2f} | SNR = {ts['snr_db'][i]:.1f} dB | BER = {ber_s}"
        ),
    )


def sahne_figuru(sistem, sen, yor, ts, kare_sayisi=110):
    rng = np.random.default_rng(7)
    g = np.linspace(-1.1, 1.1, 60)
    X, Y = np.meshgrid(g, g)
    Z = fz.yuzey(X, Y)
    nS = yor["normal_sensor"]
    a, b = sistem.robot.yaricap, sistem.sensor.yaricap
    t, konum = yor["t"], yor["konum"]
    idx = np.linspace(0, len(t) - 1, kare_sayisi).astype(int)
    snr = np.clip(ts["snr_db"], -30, None)
    yer = ts["d"] * 100

    fig = make_subplots(
        rows=2,
        cols=2,
        column_widths=[0.68, 0.32],
        horizontal_spacing=0.05,
        vertical_spacing=0.16,
        specs=[
            [{"type": "scene", "rowspan": 2}, {"type": "xy"}],
            [None, {"type": "xy"}],
        ],
        subplot_titles=("", "Sinyal/gürültü oranı (dB)", "Sensöre uzaklık (cm)"),
    )

    fig.add_trace(
        go.Surface(
            x=X,
            y=Y,
            z=Z,
            opacity=0.62,
            showscale=False,
            hoverinfo="skip",
            colorscale=[[0, "#3b362f"], [0.5, "#6b6258"], [1, "#a39887"]],
            lighting=dict(ambient=0.5, diffuse=0.8, specular=0.15, roughness=0.9),
            lightposition=ISIK,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(_enkaz_parcalari(rng), row=1, col=1)
    fig.add_trace(_donatilar(rng), row=1, col=1)
    sp = _torus(np.zeros(3), nS, b, 0.006, 40, 8)
    ya, yb, yc = _torus_yuzler(40, 8)
    fig.add_trace(
        go.Mesh3d(
            x=sp[:, 0],
            y=sp[:, 1],
            z=sp[:, 2],
            i=ya,
            j=yb,
            k=yc,
            color=BAKIR,
            lighting=IS_ISIGI,
            lightposition=ISIK,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    i0 = idx[0]
    d0 = int(ts["durum"][i0])
    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[0],
            mode="markers",
            hoverinfo="skip",
            marker=dict(size=9, color=RENK[d0], line=dict(color="#f2efe8", width=2)),
        ),
        row=1,
        col=1,
    )
    rp = _torus(konum[i0], yor["normal"][i0], a, 0.008)
    ra, rb, rc = _torus_yuzler()
    fig.add_trace(
        go.Mesh3d(
            x=rp[:, 0],
            y=rp[:, 1],
            z=rp[:, 2],
            i=ra,
            j=rb,
            k=rc,
            color=BAKIR,
            lighting=IS_ISIGI,
            lightposition=ISIK,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    gv = _robot_govde(konum[i0], yor["normal"][i0], yor["yon"][i0])
    fig.add_trace(
        go.Mesh3d(
            x=gv[:, 0],
            y=gv[:, 1],
            z=gv[:, 2],
            i=_GOVDE_YUZ[:, 0],
            j=_GOVDE_YUZ[:, 1],
            k=_GOVDE_YUZ[:, 2],
            vertexcolor=_GOVDE_RENK,
            flatshading=True,
            lighting=IS_ISIGI,
            lightposition=ISIK,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fx, fy, fz_ = _alan_cizgileri(konum[i0], yor["normal"][i0], a)
    fig.add_trace(
        go.Scatter3d(
            x=fx,
            y=fy,
            z=fz_,
            mode="lines",
            line=dict(color=RENK[d0], width=2),
            opacity=0.5,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=[konum[i0][0], 0],
            y=[konum[i0][1], 0],
            z=[konum[i0][2], 0],
            mode="lines",
            line=dict(color=RENK[d0], width=5, dash="dot"),
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter3d(
            x=konum[:, 0],
            y=konum[:, 1],
            z=konum[:, 2],
            mode="lines",
            hoverinfo="skip",
            line=dict(
                color=ts["durum"], colorscale=DURUM_SKALA, cmin=0, cmax=2, width=6
            ),
        ),
        row=1,
        col=1,
    )

    esik_g, esik_r = fz.snr_esigi_db(fz.BER_GUVENLI), fz.snr_esigi_db(fz.BER_RISKLI)
    fig.add_trace(
        go.Scatter(
            x=t,
            y=snr,
            mode="lines",
            line=dict(color="#c9c2b4", width=2),
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[t[i0]],
            y=[snr[i0]],
            mode="markers",
            hoverinfo="skip",
            marker=dict(size=12, color=RENK[d0], line=dict(color="#f2efe8", width=2)),
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=t,
            y=yer,
            mode="lines",
            line=dict(color="#c9c2b4", width=2),
            hoverinfo="skip",
        ),
        row=2,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=[t[i0]],
            y=[yer[i0]],
            mode="markers",
            hoverinfo="skip",
            marker=dict(size=12, color=RENK[d0], line=dict(color="#f2efe8", width=2)),
        ),
        row=2,
        col=2,
    )
    for esik, renk in ((esik_g, RENK[0]), (esik_r, RENK[2])):
        fig.add_trace(
            go.Scatter(
                x=[0, t[-1]],
                y=[esik, esik],
                mode="lines",
                hoverinfo="skip",
                line=dict(color=renk, dash="dash", width=1),
            ),
            row=1,
            col=2,
        )

    temel = list(fig.layout.annotations)
    ids = [4, 5, 6, 7, 8, 11, 13]
    kareler = []
    for n_, i in enumerate(idx):
        p, n, yon, dur = konum[i], yor["normal"][i], yor["yon"][i], int(ts["durum"][i])
        c = RENK[dur]
        rp = _torus(p, n, a, 0.008)
        gv = _robot_govde(p, n, yon)
        fx, fy, fz_ = _alan_cizgileri(p, n, a)
        imlec = dict(size=12, color=c, line=dict(color="#f2efe8", width=2))
        kareler.append(
            go.Frame(
                name=str(n_),
                traces=ids,
                layout=dict(annotations=temel + [_hud(ts, t, i, dur)]),
                data=[
                    go.Scatter3d(
                        marker=dict(
                            size=9, color=c, line=dict(color="#f2efe8", width=2)
                        )
                    ),
                    go.Mesh3d(x=rp[:, 0], y=rp[:, 1], z=rp[:, 2]),
                    go.Mesh3d(x=gv[:, 0], y=gv[:, 1], z=gv[:, 2]),
                    go.Scatter3d(x=fx, y=fy, z=fz_, line=dict(color=c, width=2)),
                    go.Scatter3d(
                        x=[p[0], 0],
                        y=[p[1], 0],
                        z=[p[2], 0],
                        line=dict(color=c, width=5, dash="dot"),
                    ),
                    go.Scatter(x=[t[i]], y=[snr[i]], marker=imlec),
                    go.Scatter(x=[t[i]], y=[yer[i]], marker=imlec),
                ],
            )
        )
    fig.frames = kareler

    eksen = dict(visible=False, range=[-1.1, 1.1])
    etiket = lambda x, y, z, m, ax, ay: dict(
        x=x,
        y=y,
        z=z,
        text=m,
        showarrow=True,
        arrowcolor="#c9c2b4",
        arrowwidth=1,
        ax=ax,
        ay=ay,
        font=dict(color="#f2efe8", size=13),
        bgcolor="rgba(20,23,26,.75)",
    )
    fig.update_layout(
        height=700,
        margin=dict(l=0, r=10, t=10, b=70),
        paper_bgcolor="#14171a",
        showlegend=False,
        font=dict(color="#c9c2b4", family="Barlow, sans-serif"),
        annotations=temel + [_hud(ts, t, i0, d0)],
        scene=dict(
            xaxis=eksen,
            yaxis=eksen,
            zaxis=dict(visible=False, range=[-0.25, 0.7]),
            aspectmode="manual",
            aspectratio=dict(x=1, y=1, z=0.4),
            bgcolor="#14171a",
            camera=dict(eye=dict(x=1.35, y=-1.45, z=0.85)),
            annotations=[
                etiket(0, 0, 0, "Gömülü sensör", -60, 55),
                etiket(0.05, 0.05, 0.34, "Enkaz yığını", 55, -45),
            ],
        ),
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=0.0,
                y=0.0,
                yanchor="top",
                pad=dict(t=12),
                bgcolor="#2c3136",
                font=dict(color="#f2efe8"),
                buttons=[
                    dict(
                        label="Oynat",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=70, redraw=True),
                                fromcurrent=True,
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                    dict(
                        label="Durdur",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                frame=dict(duration=0, redraw=False),
                                mode="immediate",
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                x=0.16,
                y=0.0,
                yanchor="top",
                len=0.8,
                pad=dict(t=12),
                currentvalue=dict(visible=False),
                font=dict(color="#c9c2b4"),
                tickcolor="#6b6258",
                steps=[
                    dict(
                        method="animate",
                        label=f"{t[i]:.0f}",
                        args=[
                            [str(k)],
                            dict(
                                mode="immediate",
                                frame=dict(duration=0, redraw=True),
                                transition=dict(duration=0),
                            ),
                        ],
                    )
                    for k, i in enumerate(idx)
                ],
            )
        ],
    )
    fig.update_xaxes(
        gridcolor="#2a2e33", zeroline=False, title_text="Zaman (s)", row=2, col=2
    )
    fig.update_xaxes(gridcolor="#2a2e33", zeroline=False, row=1, col=2)
    fig.update_yaxes(gridcolor="#2a2e33", zeroline=False)
    fig.update_xaxes(range=[0, t[-1]])
    return fig
