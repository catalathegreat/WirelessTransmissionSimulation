"""Enkaz altı kablosuz enerji ve veri bağlantısının fizik modeli.

Robot bobini (Tx) enkaz yüzeyinde gezer, gömülü sensör bobini (Rx) sabittir.
Tüm uzunluklar metre, açılar derece, frekans Hz, gerilim volt cinsindendir.
"""

from dataclasses import dataclass
from math import erfc, pi

import numpy as np

MU0 = 4e-7 * pi
RHO_CU = 1.68e-8
ALFA_CU = 0.00393
K_B = 1.380649e-23

GUVENLI, RISKLI, KOPUK = 0, 1, 2
DURUM_ADI = ("GÜVENLİ", "RİSKLİ", "KOPUK")
BER_GUVENLI = 1e-4
BER_RISKLI = 1e-2

_erfc = np.vectorize(erfc, otypes=[float])


@dataclass(frozen=True)
class Bobin:
    yaricap: float
    tur: int
    tel_r: float = 0.5e-3

    @property
    def induktans(self):
        a, w = self.yaricap, self.tel_r
        return MU0 * self.tur**2 * a * (np.log(8 * a / w) - 2)

    def direnc(self, f, sicaklik=20.0):
        rho = RHO_CU * (1 + ALFA_CU * (sicaklik - 20.0))
        boy = 2 * pi * self.yaricap * self.tur
        r_dc = rho * boy / (pi * self.tel_r**2)
        delta = np.sqrt(rho / (pi * f * MU0))
        return r_dc * max(1.0, self.tel_r / (2 * delta))


@dataclass(frozen=True)
class Sistem:
    robot: Bobin = Bobin(0.08, 20)
    sensor: Bobin = Bobin(0.03, 30)
    frekans: float = 100e3
    tx_akim: float = 0.5
    tx_guc: float = 2.0
    p_gerekli: float = 2e-3
    bant: float = 5e3
    ns: int = 40


@dataclass(frozen=True)
class Senaryo:
    ad: str
    metal: float
    iletkenlik: float
    sicaklik: float
    konum_sapma: float
    aci_sapma: float
    emi: float
    artci: int
    aciklama: str


SENARYOLAR = {
    "Referans": Senaryo(
        "Referans", 0.0, 0.0, 20.0, 0.0, 0.0, 20e-6, 0, "Bozulmasız laboratuvar koşulu."
    ),
    "Deprem": Senaryo(
        "Deprem",
        0.6,
        0.01,
        25.0,
        0.012,
        6.0,
        1.5e-3,
        2,
        "Betonarme enkaz: donatı ve metal parçalar, artçı sarsıntılar.",
    ),
    "Sel": Senaryo(
        "Sel",
        0.2,
        0.8,
        12.0,
        0.008,
        4.0,
        0.8e-3,
        0,
        "Çamur ve su altında kalmış gövde: yüksek iletkenlik.",
    ),
    "Yangın": Senaryo(
        "Yangın",
        0.3,
        0.02,
        140.0,
        0.010,
        5.0,
        2.5e-3,
        1,
        "Isınan bakır teller, ark ve elektrik şebekesi gürültüsü.",
    ),
}


# ---------------------------------------------------------------- bobin çifti
def _baz(n):
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    yardim = np.where(np.abs(n[..., :1]) > 0.9, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
    e1 = np.cross(n, yardim)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    return e1, np.cross(n, e1), n


def _halka(merkez, normal, yaricap, ns):
    t = (np.arange(ns) + 0.5) * 2 * pi / ns
    e1, e2, _ = _baz(normal)
    c, s = np.cos(t)[:, None], np.sin(t)[:, None]
    nokta = merkez[..., None, :] + yaricap * (
        c * e1[..., None, :] + s * e2[..., None, :]
    )
    yon = yaricap * (2 * pi / ns) * (-s * e1[..., None, :] + c * e2[..., None, :])
    return nokta, yon


def karsilikli_induktans(sistem, konum, normal_robot, normal_sensor, parca=64):
    """Neumann integrali ile |M| (H). konum: (P,3), normal_robot: (P,3)."""
    konum = np.atleast_2d(konum)
    normal_robot = np.atleast_2d(normal_robot)
    ns = sistem.ns
    p1, d1 = _halka(
        np.zeros(3), np.asarray(normal_sensor, float), sistem.sensor.yaricap, ns
    )
    cikti = np.empty(len(konum))
    for i in range(0, len(konum), parca):
        p2, d2 = _halka(
            konum[i : i + parca], normal_robot[i : i + parca], sistem.robot.yaricap, ns
        )
        nokta = np.einsum("ik,pjk->pij", d1, d2)
        uzak = np.linalg.norm(p1[None, :, None, :] - p2[:, None, :, :], axis=-1)
        cikti[i : i + parca] = (nokta / uzak).sum(axis=(1, 2))
    return np.abs(MU0 * sistem.robot.tur * sistem.sensor.tur / (4 * pi) * cikti)


# ---------------------------------------------------------------- bağlantı
def baglanti(sistem, sen, konum, normal_robot, normal_sensor):
    """Konum ve yönelim dizileri için k, verim, SNR, BER ve durum hesaplar."""
    konum = np.atleast_2d(konum)
    f, w = sistem.frekans, 2 * pi * sistem.frekans
    M = karsilikli_induktans(sistem, konum, normal_robot, normal_sensor)
    L1, L2 = sistem.robot.induktans, sistem.sensor.induktans

    d = np.linalg.norm(konum, axis=1)
    if sen.iletkenlik > 0:
        delta_m = np.sqrt(2 / (w * MU0 * sen.iletkenlik))
        zayif = np.exp(-d / delta_m)
    else:
        zayif = 1.0
    k = (
        M / np.sqrt(L1 * L2) * (1 - 0.35 * sen.metal) * zayif
    )  # shortcut: kuplaj katsayısı 1-0.35m ampirik, prototiple kalibre edilmeli

    sonum = (
        1 + 3 * sen.metal
    )  # shortcut: Q sönümleme 1/(1+3m) ampirik, prototiple kalibre edilmeli
    Q1 = w * L1 / sistem.robot.direnc(f, sen.sicaklik) / sonum
    Q2 = w * L2 / sistem.sensor.direnc(f, sen.sicaklik) / sonum
    x = k**2 * Q1 * Q2
    verim = x / (1 + np.sqrt(1 + x)) ** 2
    p_alinan = verim * sistem.tx_guc

    v_isaret = w * k * np.sqrt(L1 * L2) * sistem.tx_akim
    r2 = sistem.sensor.direnc(f, sen.sicaklik)
    v_gurultu = np.sqrt(
        4 * K_B * (273.15 + sen.sicaklik) * r2 * sistem.bant + sen.emi**2
    )
    snr = (v_isaret / v_gurultu) ** 2
    ber = 0.5 * _erfc(np.sqrt(snr / 2))

    durum = np.where(
        ber <= BER_GUVENLI, GUVENLI, np.where(ber <= BER_RISKLI, RISKLI, KOPUK)
    )
    durum = np.where((p_alinan < sistem.p_gerekli) & (durum == GUVENLI), RISKLI, durum)
    return dict(
        d=d,
        k=k,
        verim=verim,
        p=p_alinan,
        snr_db=10 * np.log10(np.maximum(snr, 1e-12)),
        ber=ber,
        durum=durum.astype(int),
    )


def snr_esigi_db(ber):
    """Verilen BER'e karşılık gelen SNR (dB), ikili bölmeyle."""
    alt, ust = 0.0, 1e4
    for _ in range(80):
        orta = (alt + ust) / 2
        if 0.5 * erfc(np.sqrt(orta / 2)) > ber:
            alt = orta
        else:
            ust = orta
    return 10 * np.log10(ust)


def eksen_normali(egim, yon=0.0):
    e, y = np.radians(egim), np.radians(yon)
    return np.array([np.sin(e) * np.cos(y), np.sin(e) * np.sin(y), np.cos(e)])


# ---------------------------------------------------------------- saha ve rota
def yuzey(x, y, tepe=0.30, yayilim=0.38):
    kaba = 0.025 * np.sin(9 * x + 1.3) * np.cos(7 * y) + 0.015 * np.sin(17 * (x + y))
    return tepe * np.exp(-(x**2 + y**2) / (2 * yayilim**2)) + kaba * np.exp(
        -(x**2 + y**2) / 1.2
    )


def _ou(n, dt, tau, sigma, rng, carpan):
    z = np.zeros(n)
    for i in range(1, n):
        z[i] = (
            z[i - 1] * (1 - dt / tau)
            + sigma * np.sqrt(2 * dt / tau) * rng.standard_normal() * carpan[i]
        )
    return z


def yorunge(sen, sure=60.0, dt=0.1, tohum=0, sensor_egimi=20.0, aralik=0.07):
    """Robotun enkaz yüzeyindeki rotası, yönelimi ve titreşimi."""
    rng = np.random.default_rng(tohum)
    n = int(sure / dt) + 1
    t = np.arange(n) * dt
    nokta = np.array(
        [
            [-0.75, -0.45],
            [-0.4, -0.2],
            [-0.12, 0.08],
            [0.0, 0.0],
            [0.15, -0.1],
            [0.4, 0.2],
            [0.75, 0.45],
        ]
    )
    ark = np.r_[0, np.cumsum(np.linalg.norm(np.diff(nokta, axis=0), axis=1))]
    s = (t / sure) ** 1.0
    s = 0.5 - 0.5 * np.cos(pi * s)
    xy = np.stack([np.interp(s * ark[-1], ark, nokta[:, i]) for i in range(2)], axis=1)
    cekirdek = np.ones(15) / 15
    xy = np.stack(
        [
            np.convolve(np.pad(xy[:, i], 7, mode="edge"), cekirdek, "valid")
            for i in range(2)
        ],
        axis=1,
    )

    carpan = np.ones(n)
    for _ in range(sen.artci):
        tb = rng.uniform(0.2, 0.8) * sure
        carpan += 3.0 * np.exp(-((t - tb) ** 2) / (2 * 1.0**2))

    jx, jy, jz = (_ou(n, dt, 0.5, sen.konum_sapma, rng, carpan) for _ in range(3))
    h = 1e-3
    gx = (yuzey(xy[:, 0] + h, xy[:, 1]) - yuzey(xy[:, 0] - h, xy[:, 1])) / (2 * h)
    gy = (yuzey(xy[:, 0], xy[:, 1] + h) - yuzey(xy[:, 0], xy[:, 1] - h)) / (2 * h)
    yuz_n = np.stack([-gx, -gy, np.ones(n)], axis=1)
    yuz_n += np.stack(
        [np.radians(_ou(n, dt, 0.5, sen.aci_sapma, rng, carpan)) for _ in range(2)]
        + [np.zeros(n)],
        axis=1,
    )
    normal = yuz_n / np.linalg.norm(yuz_n, axis=1, keepdims=True)

    konum = np.stack(
        [xy[:, 0] + jx, xy[:, 1] + jy, yuzey(xy[:, 0], xy[:, 1]) + aralik + jz], axis=1
    )
    konum[:, 2] = np.maximum(konum[:, 2], yuzey(xy[:, 0], xy[:, 1]) + 0.03)
    yon = np.gradient(xy, axis=0)
    yon = np.c_[yon, np.zeros(n)]
    yon /= np.maximum(np.linalg.norm(yon, axis=1, keepdims=True), 1e-9)
    return dict(
        t=t,
        konum=konum,
        normal=normal,
        yon=yon,
        normal_sensor=eksen_normali(sensor_egimi, 30.0),
    )


def zaman_serisi(sistem, sen, yor):
    sonuc = baglanti(sistem, sen, yor["konum"], yor["normal"], yor["normal_sensor"])
    c = np.clip(np.einsum("ij,j->i", yor["normal"], yor["normal_sensor"]), -1, 1)
    sonuc["aci"] = np.degrees(np.arccos(np.abs(c)))
    sonuc["yanal"] = np.linalg.norm(yor["konum"][:, :2], axis=1)
    sonuc["t"] = yor["t"]
    return sonuc


def ozet(ts, sistem):
    t, durum = ts["t"], ts["durum"]
    dt = t[1] - t[0]
    guvenli = durum == GUVENLI
    kopuk = durum != GUVENLI
    baglandi = np.flatnonzero(guvenli)
    ilk = None
    if len(baglandi):
        sonra = np.flatnonzero(kopuk[baglandi[0] :])
        ilk = t[baglandi[0] + sonra[0]] if len(sonra) else None
    en_uzun = max(
        (
            len(g)
            for g in np.split(kopuk, np.flatnonzero(np.diff(kopuk)) + 1)
            if g.all()
        ),
        default=0,
    )
    return dict(
        guvenilir_yuzde=100 * guvenli.mean(),
        ilk_baglanti_s=t[baglandi[0]] if len(baglandi) else None,
        ilk_kesinti_s=ilk,
        en_uzun_kesinti_s=en_uzun * dt,
        enerji_mj=float(np.sum(ts["p"]) * dt * 1e3),
        min_snr_db=float(ts["snr_db"].min()),
    )


# ---------------------------------------------------------------- taramalar
def eksenel_tarama(sistem, sen, mesafe, egim=0.0, kayma=0.0, normal_sensor=None):
    """Sensörün ekseni boyunca uzaklaşma; egim sensöre göre robot eğimi, kayma yanal ofset."""
    mesafe = np.asarray(mesafe, float)
    ns_ = eksen_normali(0.0) if normal_sensor is None else normal_sensor
    konum = np.stack([kayma + 0 * mesafe, 0 * mesafe, mesafe], axis=1)
    nr = np.tile(eksen_normali(egim), (len(mesafe), 1))
    return baglanti(sistem, sen, konum, nr, ns_)


def menzil(sistem, sen, egim=0.0, kayma=0.0, d_max=1.2, adim=150):
    """Güvenli durumun görüldüğü en büyük eksen uzaklığı (m); hiç yoksa 0."""
    d = np.linspace(0.03, d_max, adim)
    s = eksenel_tarama(sistem, sen, d, egim, kayma)
    iyi = np.flatnonzero(s["durum"] == GUVENLI)
    return float(d[iyi[-1]]) if len(iyi) else 0.0


def harita(sistem, sen, eksen, n=32, d_max=1.0):
    """Mesafe–açı veya mesafe–kayma düzleminde durum, BER ve verim matrisi."""
    d = np.linspace(0.04, d_max, n)
    y = np.linspace(0, 90, n) if eksen == "aci" else np.linspace(0, 0.5, n)
    D, Y = np.meshgrid(d, y)
    egim = Y.ravel() if eksen == "aci" else np.zeros(D.size)
    kayma = Y.ravel() if eksen == "kayma" else np.zeros(D.size)
    konum = np.stack([kayma, np.zeros(D.size), D.ravel()], axis=1)
    nr = np.stack(
        [np.sin(np.radians(egim)), 0 * egim, np.cos(np.radians(egim))], axis=1
    )
    s = baglanti(sistem, sen, konum, nr, eksen_normali(0.0))
    sek = D.shape
    return d, y, {k: v.reshape(sek) for k, v in s.items()}


def senaryo_karsilastir(sistem, yor_fn, sensor_egimi=20.0):
    satirlar = []
    for ad, sen in SENARYOLAR.items():
        ts = zaman_serisi(sistem, sen, yor_fn(sen))
        o = ozet(ts, sistem)
        satirlar.append(
            {
                "Senaryo": ad,
                "Güvenilir süre (%)": round(o["guvenilir_yuzde"], 1),
                "Maks. menzil (cm)": round(100 * menzil(sistem, sen), 1),
                "Alınan enerji (mJ)": round(o["enerji_mj"], 2),
                "Min. SNR (dB)": round(o["min_snr_db"], 1),
            }
        )
    return satirlar


def monte_carlo(sistem, sen, n_kosu=20, sure=60.0, sensor_egimi=20.0):
    yuzde, enerji = [], []
    for tohum in range(n_kosu):
        ts = zaman_serisi(sistem, sen, yorunge(sen, sure, 0.25, tohum, sensor_egimi))
        o = ozet(ts, sistem)
        yuzde.append(o["guvenilir_yuzde"])
        enerji.append(o["enerji_mj"])
    return np.array(yuzde), np.array(enerji)


# ---------------------------------------------------------------- sinyale duyarlı rota
def adaptif_yorunge(sistem, sen, yor, adim_kazanci=0.35):
    """Bağlantı koptuğunda robot son güvenli konuma doğru geri çekilir."""
    konum = yor["konum"].copy()
    n = len(konum)
    xy0 = konum[:, :2].copy()
    z_ofset = konum[:, 2] - yuzey(xy0[:, 0], xy0[:, 1])
    ofset = np.zeros(2)
    son_iyi = None
    for i in range(n):
        x, y = xy0[i] + ofset
        konum[i] = (x, y, yuzey(x, y) + z_ofset[i])
        durum = baglanti(
            sistem,
            sen,
            konum[i : i + 1],
            yor["normal"][i : i + 1],
            yor["normal_sensor"],
        )["durum"][0]
        if durum == GUVENLI:
            son_iyi = np.array([x, y])
        elif son_iyi is not None:
            ofset = ofset + adim_kazanci * (son_iyi - np.array([x, y]))
    yeni = dict(yor)
    yeni["konum"] = konum
    return yeni
