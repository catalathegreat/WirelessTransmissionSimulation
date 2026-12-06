"""Fizik çekirdeği testleri: python -m pytest -q"""

import itertools as it

import numpy as np

import fizik as fz

REF = fz.SENARYOLAR["Referans"]


def _m(sis, d, egim=0.0):
    """Verilen mesafe (ve opsiyonel eğim) için kuplamalı indüktans M (H)."""
    r = fz.eksenel_tarama(sis, REF, np.array([d]), egim=egim)
    return r["k"][0] * np.sqrt(sis.robot.induktans * sis.sensor.induktans)


def test_uzak_alan_dipol_limiti():
    # Uzak alanda (15 bobin yarıçapı) sayısal Neumann sonucu dipol yaklaşımıyle %2 içinde aynı olmalı.
    s = fz.Sistem(ns=64)
    d = 15 * s.robot.yaricap
    dip = (
        fz.MU0
        * np.pi
        * s.robot.yaricap**2
        * s.sensor.yaricap**2
        / (2 * d**3)
        * s.robot.tur
        * s.sensor.tur
    )
    assert abs(_m(s, d) / dip - 1) < 0.02


def test_karsilikli_induktans_simetrik():
    # Bobin rollerini (Tx/Rx) değiştirdiğinde M değişmemeli (reciprocite).
    a, b = fz.Bobin(0.08, 20), fz.Bobin(0.03, 30)
    m1 = _m(fz.Sistem(robot=a, sensor=b), 0.2)
    m2 = _m(fz.Sistem(robot=b, sensor=a), 0.2)
    assert abs(m1 / m2 - 1) < 1e-3


def test_k_uzaklikla_azalir_egimle_azalir():
    # Kuplam katsayısı k, mesafe arttıkça azalmalı; aynı mesafede eğim arttıkça da azalmalı.
    s = fz.Sistem()
    k = [_m(s, d) for d in (0.1, 0.2, 0.4, 0.8)]
    assert all(x > y for x, y in it.pairwise(k))
    assert _m(s, 0.3, 0) > _m(s, 0.3, 45) > _m(s, 0.3, 80)


def test_sicaklik_verimi_dusurur():
    # Yüksek sıcaklık bakır direncini arttırır, dolayısıyla verim düşmeli (20 °C vs 150 °C).
    s = fz.Sistem()
    soguk = fz.eksenel_tarama(
        s, fz.Senaryo("a", 0, 0, 20, 0, 0, 0, 0, ""), np.array([0.2])
    )
    sicak = fz.eksenel_tarama(
        s, fz.Senaryo("b", 0, 0, 150, 0, 0, 0, 0, ""), np.array([0.2])
    )
    assert sicak["verim"][0] < soguk["verim"][0]


def test_afet_menzili_referanstan_kisa():
    # Bozulmasız referans senaryosunun menzili, Deprem/Sel/Yangın'dan uzun olmalı.
    s = fz.Sistem()
    ref = fz.menzil(s, REF)
    assert all(
        fz.menzil(s, fz.SENARYOLAR[a]) < ref for a in ("Deprem", "Sel", "Yangın")
    )


def test_yorunge_tohumla_tekrarlanir():
    # Aynı rastgelelik tohumu ile rota belirli olmalı (tekrarlanabilirlik).
    sen = fz.SENARYOLAR["Deprem"]
    a, b = fz.yorunge(sen, 20, 0.1, 3), fz.yorunge(sen, 20, 0.1, 3)
    assert np.array_equal(a["konum"], b["konum"])


def test_durum_ber_esiklerine_uyar():
    # Yakınlıkta güvenli, uzakta kopuk olmalı; durum yumuşaksız (monoton) ilerlemeli.
    s = fz.Sistem()
    r = fz.eksenel_tarama(s, REF, np.linspace(0.05, 1.5, 40))
    assert r["durum"][0] == fz.GUVENLI and r["durum"][-1] != fz.GUVENLI
    assert np.all(np.diff(r["durum"]) >= 0)


def test_hipotezler_cikti_verir():
    # Hipotez motoru H1–H5 döndürmeli; H1 ve H3 Deprem senaryosu için desteklenmeli.
    import hipotez as hp

    s = fz.Sistem()
    sonuc = hp.tumunu_sina(s, fz.SENARYOLAR["Deprem"], n_kosu=4)
    assert [r.kod for r in sonuc] == ["H1", "H2", "H3", "H4", "H5"]
    assert sonuc[0].destek and sonuc[2].destek
