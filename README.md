# Enkaz Link

Enkaz altındaki bir sensör ile arama robotu arasındaki temassız (indüktif) enerji ve veri bağlantısının,
afet koşullarında hangi noktaya kadar güvenilir kaldığını inceleyen fizik simülasyonu. TÜBİTAK 2204-A fizik projesi.

## Çalıştırma

    pip install -r requirements.txt
    streamlit run app.py

Testler: `python -m pytest -q`

## Dosyalar

| Dosya | Görev |
|---|---|
| `fizik.py` | Neumann integrali ile M ve k, Q'ya bağlı verim, SNR/BER, afet senaryoları, rota ve zaman serisi, haritalar, Monte Carlo |
| `sahne.py` | 3B enkaz sahnesi, robot ve bobin ağları, alan çizgileri, kare kare animasyon |
| `hipotez.py` | H1–H5 hipotezlerinin simülasyonla otomatik sınanması ve rapor metni |
| `app.py` | Streamlit arayüzü (6 sekme) |
| `test_fizik.py` | Dipol limiti, simetri, monotonluk ve senaryo sıralaması testleri |

## Model özeti

- Bobin çifti: mesafe, yanal kayma ve eğim tek Neumann integralinde birlikte hesaplanır.
- Verim: `η = k²Q₁Q₂ / (1 + √(1 + k²Q₁Q₂))²`
- Güvenilirlik: SNR'dan BER; BER ≤ 1e-4 ve alınan güç ≥ sensör gereksinimi ise güvenli, BER > 1e-2 ise kopuk.
- Afet etkileri: metal/donatı, ortam iletkenliği, sıcaklık, konum/eğim titreşimi, artçı sarsıntı, EMI.

## Dürüst sınırlar

Metal/donatı katsayıları (`1/(1+3m)`, `1−0,35m`) ampiriktir ve prototip ölçümüyle kalibre edilmelidir. Bu katsayılar `fizik.py` içinde `shortcut:` yorumu ile işaretlenmiştir.
Toz kHz bandında manyetik alanı ölçülebilir ölçüde etkilemediği için modele alınmamıştır.
Çamur iletkenliği 100 kHz'de küçük etki yapar; frekans artırıldığında etki belirginleşir.

## Geliştirici notları

- `test_fizik.py`'deki her testin amacı satır içi Türkçe yorumla açıklanmıştır.
- `hipotez_grafigi` (H1) boş `veri` ile çağrıldığında çökmez; `d1`/`d2` yoksa geçiş bandı çizilmez.
