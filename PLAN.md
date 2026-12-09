# LagGuard — Teslim Planı (son tarih: 10 Aralık 2026)

**Teslim edilecekler:** (1) Bölüm 5'e kadar rapor, (2) çalışan basit sistem.
**Kural:** Raporda yalnızca gerçekten çalıştırılmış deneylerin sonuçları yer alır.
**Altın kural:** Her günün sonunda sistem *çalışır durumda* olur ve commit'lenir.
Bir gün kayarsa "Zaman kalırsa" bölümünden kesilir, çekirdekten asla.

---

## Çekirdek (mutlaka) — 2–6 Aralık

### Gün 1 · 2 Ara (Çar) — Veri + ilk model
- [x] WSL2 Ubuntu, uv, Python 3.12, VS Code eklentileri
- [x] Proje iskeleti, config, şema, git
- [x] Paket kurulumu (uv sync)
- [x] Parser + doğrulama gerçek veride → `data/processed/yuvacik.parquet`
- [x] Testler yeşil (`uv run pytest`) — 12/12
- [x] Persistence / Ridge / XGBoost, h = 1, 7, 30 → `outputs/baseline_results.csv`
- [x] İlk commit (94d17cb, yalnızca yerel)

**Bulgu (rapora girecek):** `inflow_m3d` / `discharge_m3d` t gününün değeri, t→t+1 hacim
değişimiyle 0.974 korelasyonlu (t-1→t ile 0.687): ertesi günün su bütçesinden geri hesaplanıyor.
Özelliklerde 1 gün gecikmeyle kullanılıyor; aksi hâlde h=1 skoru sahte biçimde %90 çıkıyordu.

**Bitti sayılır:** Parquet var, testler geçiyor, 9 sonuç satırı MLflow'da.

### Gün 2 · 3 Ara (Per) — Model kaydı + GitHub
- [x] DVC: `dvc init`, `data/raw.dvc` + `dvc.yaml` ingest aşaması, yerel remote `~/dvc-storage` (repo dışı)
- [x] MLflow'a her koşuda: veri MD5 (= DVC hash), Git commit, config + şema dosyası
- [x] MLflow Model Registry: `reservoir` v1 → `challenger`, G2 geçti → ilk `champion`
- [x] `src/models/predict.py`: `models:/reservoir@champion` yükleyip tahmin üretiyor
- [x] Model testleri: [0,1], determinizm, kaydedilen artefakt = bellekteki model (16/16 test)
- [x] PR1: 5 koşu, MAE CV = 0.0 → geçti
- [x] Sapanca: başlangıç öncesi 0 + `sapanca_active` göstergesi
- [x] GitHub repo (public, rapor 6.3 ile uyumlu): https://github.com/zynpranascn/LagGuard — yalnızca kod, veri yok
- [x] Docker Desktop indirildi ve kuruldu

**Bitti sayılır:** `predict.py` kayıtlı modelden tahmin döndürüyor; kod GitHub'da.

### Gün 3 · 4 Ara (Cum) — Docker + tahmin servisi
- [x] Docker Desktop 29.10.1 + Compose v5.8.1, Ubuntu WSL entegrasyonu, `.wslconfig` 10 GB / 4 CPU
- [x] FastAPI servisi: `/health`, `/predict`, `/model-info`, `/metrics`; tahmin günlüğü (Tablo 17)
- [x] Dockerfile + `compose.serving.yaml`, konteynerde çalışıyor (p50 15 ms, p95 17 ms; 50 istek)
- [x] Servis testleri (TestClient, sahte model) — toplam 26/26 test
- [x] Airflow 3.1.0, PostgreSQL 16, python:3.12-slim imajları önceden indirildi

**Bulgu (rapora girecek):** Uçtan uca konteyner testi bir eğitim–servis kayması yakaladı
(`sapanca_active` eğitimde tam sayı, serviste ondalık). Tüm özellikler float64 yapıldı + test eklendi.
**Not:** Servis imajı 2.5 GB (mlflow + dvc + scipy). Gün 7'de sade bir serving bağımlılık grubu ile küçültülebilir.

**Bitti sayılır:** `curl localhost:8000/predict` gerçek tahmin döndürüyor.

### Gün 4 · 5 Ara (Cmt) — Airflow pipeline
- [x] `compose.yaml`: Airflow 3.1 (LocalExecutor), PostgreSQL 16, MLflow server (Postgres backend), serve
- [x] DAG `ingest_and_validate` → (asset) → `train_and_register`; 3 Ara'da yapıldı (1 gün önde)
- [x] Kritik doğrulama hatası DAG'ı durdurur: sentetik bozuk dosya → `parse_and_validate` failed,
      sonraki 2 görev upstream_failed, eğitim tetiklenmedi, veri MD5 değişmedi
- [x] Temiz champion (git_dirty=False, commit 9d37262) Airflow ile kaydedildi; servis MLflow server'dan yüklüyor
- [x] Rapor 6.3 ile uyum: gerçek sensor (`wait_for_workbook`, reschedule) + `data/landing/` teslim klasörü
- [x] DAG bütünlük testleri (`tests/test_dags.py`, Airflow içinde 4/4); README'de başlatma/durdurma rehberi
- [x] **Tablo 27 için ölçüm:** tüm pipeline (ingest başlangıcı → kayıt + smoke test) **50,5 sn** (hedef ≤ 15 dk);
      ingest 14 s, eğitim 36,5 s (`outputs/pipeline_duration.json`). Tekrarlanabilirlik CV = 0 (PR1).
- [x] Ekran görüntüleri → `Belgeler\LagGuard-ekran` (Şekil 6: Airflow yeşil+kırmızı koşu;
      Şekil 7: MLflow reservoir v1 alias + soy etiketleri; Tablo 26 kaynağı: Runs MAE sıralı)

**Bitti sayılır:** Airflow arayüzünde DAG baştan sona yeşil, yeni model MLflow'da.

### Gün 5 · 6 Ara (Paz) — İzleme + etiket gecikmesi
- [x] Drift dedektörleri: KS (Bonferroni), PSI (10 bin, > 0.2), ADWIN — `src/monitoring/drift.py`
- [x] Mevsime göre eşlenmiş referans penceresi — `reference.py` (yıl dönümü dahil)
- [x] Etiket gecikmesi simülatörü: a(t) = t + h + d (sabit / U(1,30)) — `labels.py`
- [x] 2010–2023 replay (P0, P1 her 30 gün) — `replay.py`, MLflow deneyi `yuvacik-replay`;
      grafikler `outputs/figures/` + `Belgeler\LagGuard-ekran`
- [x] Dedektör birim testleri (sentetik kayma) + replay sızıntı testleri — toplam 40 test geçti

**Sonuçlar (h=7, d=7, seed 42, 4829 tahmin):**

| Politika | MAE | RMSE | Yeniden eğitim | Süre |
|---|---|---|---|---|
| P0 statik | 0.0177 | 0.0320 | 0 | 37 s |
| P1 her 30 gün | 0.0192 | 0.0334 | 161 | 146 s |

**Bulgu 1 (rapora girecek):** Körlemesine periyodik yeniden eğitim (P1) statik modelden *kötü*
(MAE +%8; 2012'de 0.0156 → 0.0238). Kapısız terfi, kötü modeli de canlıya alıyor → LagGuard'ın
terfi kapısı (G1–G7) için doğrudan gerekçe.
**Bulgu 2 (rapora girecek):** Raporda tanımlanan eşiklerle (PSI > 0.2, KS α/m, τ_D = 0.2)
kayma alarmı **her kontrolde** çalıyor (691/691; 2010–2011 yanlış alarm oranı %100). Hiçbir şeyin
değişmediği 2009'da bile D ≈ 0.7–0.86. Sebep: günlük seriler güçlü otokorelasyonlu; 90 günlük pencere
aslında birkaç bağımsız gözlem → PSI/KS i.i.d. varsayımı bozuluyor. Seviye özellikleri (y_now, lag'ler)
ve sıfır ağırlıklı özellikler (kar) en çok bayrak alanlar. ADWIN tahmin akışında 23 alarm
(mevsimsellik), hata akışında 0.
**Dış inceleme (Antigravity, 4 Ara) → düzeltmeler (commit 4e01909):** PSI sıfır ağırlıklı / ikili
özelliklerde hep 0 dönüyordu (doğrulandı, düzeltildi); `--seed` modele ulaşmıyordu (doğrulandı,
düzeltildi); rastgele gecikmede eval kümesi küçülüyordu; `sapanca_active` 1 gün gecikmeli yapıldı;
testler güçlendirildi (51 test). Meteoroloji aynı gün kullanılıyor → İSAŞ ölçüm saati bilinmiyor,
raporda **varsayım** olarak yazılacak.

**5 seed ile yeniden (düzeltilmiş kod, d=7, seed 42–46):**

| | P0 | P1 |
|---|---|---|
| MAE (ort. ± ss) | 0.01799 ± 0.00018 | 0.01913 ± 0.00013 |
| Fark P1 − P0 | | +0.00115 (+%6.4) |
| %95 blok bootstrap GA > 0 | | 5 seed'in 4'ünde (s46: [−0.0001, 0.0017]) |

Sonuç güçlendi ama ölçülü yazılmalı: "kapısız periyodik yeniden eğitim bu ayarlarla statik
modelden küçük ama tutarlı biçimde kötü". Alarm hâlâ 691/691 (PSI düzeltmesi alarmı azaltmaz).
Not: MLflow kapalıyken replay her koşuda ~4 dk zaman aşımı bekliyor → önce `docker compose up -d`.

**Gün 6 kararı:** 2009 üzerinde kalibrasyon (rapor 8.5 zaten öngörüyor) — seçenekler:
(a) τ_D ve PSI eşiğini 2009 boş dağılımının %95'iyle belirlemek, (b) haftalık alt örnekleme
(etkin örneklem), (c) seviye özelliklerini izlemeden çıkarmak. MAE_ref = v0'ın 2009 MAE'si (0.0215).

**Bitti sayılır:** Replay çalışıyor, alarm grafiği ve P0/P1 hata karşılaştırması var.

---

## Zaman kalırsa — 7–8 Aralık

### Gün 6 · 7 Ara (Pzt) — LagGuard — **4 Ara'da yapıldı** (commit eeeb326, 931614b)
- [x] 2009 kalibrasyonu (rapor 8.5, PR6 ≤ %5): başlangıç eşikleriyle alarm %100 → τ_D = 0.86,
      τ_P = 3.24 ile %2.5; config'e yazıldı ve donduruldu (`outputs/calibration/calibration_2009.json`)
- [x] Algoritma 1 (`src/controller/lagguard.py`): soğuma, rutin etiket kontrolü, WATCH, T_max → ESCALATE,
      alarm sonrası ΔP + blok bootstrap GA; her satırı test edildi
- [x] Terfi kapısı G1–G6 (`src/controller/gate.py`); G7 kanarya servis tarafında (rapor 8.7)
- [x] P2, P3, P3−G, P4; "gereksiz yeniden eğitim", eskalasyon, yanlış alarm metrikleri (Tablo 23)
- [x] **90 replay** (rapor 8.3: 4 politika × 4 gecikme × 5 seed + P0 ×5 + P4 ×5), 65 test geçti
- [x] `outputs/replay/table28.csv`, `h2_p3_vs_p2.csv`; şekiller `policies_mae_retrains.png`,
      `lagguard_timeline_P3_d7_s42.png` (Belgeler\LagGuard-ekran)

**MAE_ref tanımı (raporda yazılacak):** şampiyonun eğitim satırlarındaki hatası iyimser olduğu için,
aynı takvim penceresinde önceki yılların *örneklem dışı* tahmin hataları (etiketi t'ye kadar gelmiş
olanlar; ilk yıl 2009 doğrulama tahminleri) kullanıldı.

**Tablo 28 (MAE ort., 5 seed; yeniden eğitim sayısı):**

| Politika | d=1 | d=7 | d=30 | U(1,30) |
|---|---|---|---|---|
| P0 statik | 0.0180 (0) | ← | ← | ← |
| P1 30 günde bir | 0.0194 (161) | 0.0191 (161) | 0.0192 (161) | 0.0191 (161) |
| P2 drift tetik | 0.0192 (101) | 0.0192 (101) | 0.0191 (101) | 0.0191 (101) |
| **P3 LagGuard** | **0.0185 (17)** | **0.0183 (25)** | 0.0194 (50) | **0.0185 (46)** |
| P3−G kapısız | 0.0198 (19) | 0.0195 (26) | 0.0191 (48) | 0.0190 (47) |
| P4 d=0 | 0.0187 (18) | ← | ← | ← |

**Bulgular (dürüst):**
1. **H2 kısmen doğrulandı.** P3, P2'ye göre her gecikmede 2–6 kat az yeniden eğitiyor ve gereksiz
   eğitim daha az. MAE d=1, 7, U(1,30)'da P2'den *düşük*; **d=30'da** biraz yüksek (+0.0003; 5 seed'in
   2'sinde anlamlı). d=30'da etiketler T_max'tan geç geliyor → ~33 ESCALATE.
2. **Kapı (G6) işe yarıyor:** P3 < P3−G (d=1, 7, U); kapısız karar kuralı tek başına P2'den iyi değil.
   Yani kazancın kaynağı daha çok terfi kapısı; karar kuralı esas olarak eğitim sayısını azaltıyor.
3. **Hiçbir politika statik modeli (P0) geçmiyor.** Değişimi (delta) tahmin eden model bu veride
   zamanla bozulmuyor; en iyi yeniden eğitim politikası P0'a en yakın olan (P3, d=7: +%1.7).
4. **Kalibrasyon taşınmadı:** 2009'da %2.5 olan alarm oranı 2010–2011'de %38–47. Tek yıllık kararlı
   dönem kalibrasyon için yetersiz → raporda sınırlılık.
5. P4 (d=0) P3 d=7'den iyi değil: seed varyansı büyük (ss 0.0005); "etiket ne kadar erken o kadar iyi"
   bu veride gözlenmedi.

### Gün 6b · 4 Ara — Rapora uyum: eksik deneyler (commit 22c1270..)
Rapor 8. bölümde söz verilip 6. günde yapılmayanlar tamamlandı. Hepsi gerçekten koşturuldu.

- [x] **W_cur kalibrasyonu (8.5):** 2009'da W_cur ∈ {90, 120, 180} denendi, üçü de PR6'yı
      tutuyor (%2.5 / %0 / %0); 90 seçildi (en kısa = en hızlı tespit). PSI_pred eşiğinin yeniden
      ayarlanmasına rapor 5.2 izin veriyor. → Bu bir sapma değil, config'te belgelendi.
- [x] **Diebold–Mariano (8.8):** `stats.diebold_mariano` (HAC, gecikme h−1, HLN düzeltmesi);
      `outputs/replay/pairs.csv`, `pairs_summary.csv`. DM, blok bootstrap'tan **daha temkinli**:
      P1−P0 (d=7) GA 5 seed'in 4'ünde > 0, DM yalnız 1'inde anlamlı. P3 < P2: d=7'de GA 5/5,
      DM 3/5; U(1,30)'da GA 3/5, DM 3/5. P3 < P3−G: d=1 ve d=7'de GA 5/5, DM 5/5.
- [x] **Kayan MAE şekli (9.3):** `outputs/figures/rolling_mae_policies_d7.png` (180 gün, 5 seed
      ortalaması, P3 yeniden eğitimleri, Sapanca başlangıcı). 2021'de terfi eden bir P3 modeli
      hatayı P0'a göre belirgin artırıyor (G6'nın 30 günlük penceresi yanılabiliyor).
- [x] **Tablo 29 (9.4, H3):** `src/controller/gate_experiment.py`, `outputs/gate/`. 24 karar anında
      9 tür kurgulanmış model (kopya, +0.01 sapma, gürültü, ters yön, karıştırılmış etiket,
      seviye özelliksiz, tekrarlanamaz, soy bilgisi yok, şema hatası):
      **216'dan 212'si reddedildi (%98.1).** Kaçan 4'ü 30 günlük değerlendirme penceresinde gerçekten
      daha iyiydi (kural doğru işledi); 3'ü sonraki 90 günde kötü çıktı. G1/G3/G5 hatalarının
      hepsi (72/72) yakalandı. İyi aday (taze model vs. eski v0): 11 gerçekten iyi adayın yalnız
      2'si kabul edildi, kötü kabul 0 → kapı çok temkinli (kesinlik yüksek, duyarlılık düşük).
      Replay ızgarasında 148 terfinin hiçbiri değerlendirme penceresinde şampiyondan kötü değil;
      56'sı sonraki 90 günde iyileştirmedi.
      **H3:** "her bozuk modeli reddeder" kısmı tam tutmadı (%98.1); "şampiyondan kötüsünü terfi
      ettirmez" kısmı (değerlendirme penceresinde) tuttu.
- [x] **İkincil ufuklar (Tablo 22; P0/P2/P3, d=7, 5 seed)** — `outputs/horizons/table_horizons.csv`:

| h | P0 MAE | P2 MAE (eğitim) | P3 MAE (eğitim) | P3−P2 anlamlı (GA / DM) |
|---|---|---|---|---|
| 1 | 0.0025 | **0.0022** (101) | 0.0023 (29) | P3 kötü 5/5 / 4/5 |
| 7 | **0.0180** | 0.0192 (101) | 0.0183 (25) | P3 iyi 5/5 / 3/5 |
| 30 | **0.0584** | 0.0640 (102) | 0.0625 (36) | P3 iyi 1/5 / 0/5 |

      h=1'de yeniden eğitim işe yarıyor (P2 en iyi) ve H2 tutmuyor. h=30'da blok = h = 30 olduğu
      için W_cur'daki ~53 etiket rutin ΔP kontrolüne yetmiyor (en az 2·blok gerekir) → LagGuard
      yalnız drift yolunu kullanıyor, 36 ESCALATE. Tasarımın bir sınırı; raporda yazılmalı.
- [x] **Duyarlılık analizi (10.4, Tablo 33; d=7, 3 seed)** — `outputs/sensitivity/table33.csv`.
      "P3, P2'den az eğitir" sıralaması **her ayarda** korunuyor. "P3'ün MAE'si P2'den düşük"
      sıralaması 16 ayarın 13'ünde korunuyor; bozulduğu yerler: τ_D = 0.2 ve 0.5 (kalibrasyon
      öncesi değerler: alarm %100) ve V = 14 gün. T_max = 14 → 46 eskalasyon; τ_L = 0.7 → 33.
      Daha uzun W_cur (120/180) yanlış alarmı azaltmıyor, artırıyor (2010–11: %61 / %64).
- [x] **Drift enjeksiyonu (8.6, Tablo 24; t0 = 2017-01-01, pencere 2010→2018-06, 3 seed)** —
      `src/monitoring/scenarios.py`, `outputs/scenarios/table24_results.csv`. t0'dan önce veri aynı
      (test edildi); karşılaştırma aynı penceredeki S0 koşusuyla.

| Senaryo | Beklenen | P3 (d=7) gözlenen | P2 |
|---|---|---|---|
| S1 +5 °C (sanal) | RETRAIN yok | S0 ile aynı (0.7 eğitim), MAE farkı 0 ✓ | 10 eğitim (S0 ile aynı) |
| S2 debi/1000 (veri hatası) | drift olarak görülür | 6.3 eğitim (S0: 0.7), MAE +0.009 | MAE +0.015 |
| S3 ek çekiş (gerçek) | etiket gelince RETRAIN | 3.3 eğitim (S0: 0.7), MAE +0.0012 | MAE +0.0018 |
| S4 kademeli (gerçek) | RETRAIN/ESCALATE | 1 eğitim, MAE etkisi yok (−0.0002) | etkisi yok |
| S5 etiket kesintisi | WATCH → ESCALATE | ilk eylem ESCALATE (~24 gün), 3.3 ESCALATE, terfi 0 ✓ | etkisiz (10 eğitim) |

      **Önemli sınırlılık:** 2017'de drift zaten kontrollerin ~%55–60'ında "yüksek" (kalibrasyon
      taşınmadı) ve ilk alarmda **bütün** özellikler işaretli → S1/S2'nin hangi özelliği bozduğu
      drift dedektöründen okunamıyor; "tespit gecikmesi" (ilk RETRAIN/ESCALATE) S0'da da var
      (64 gün), S3'te 70 gün → enjekte drift'i S0'dan ayıran şey eylem **sayısı** ve MAE, tespit
      zamanı değil. S3'te "gecikme d ile büyür" gözlenmedi (d=30'da T_max yüzünden erken ESCALATE).
      Senaryolar stilize (taşma ve işletme tepkisi yok), modülde yazılı.

- [x] **Electricity (OpenML 151, rapor 8.2 / 10.6)** — `configs/electricity.yaml`,
      `src/data/electricity.py`, `src/models/classifier.py`; sonuçlar `outputs/electricity/replay/`,
      şekiller `outputs/figures/electricity/`. Aynı replay, LagGuard ve kapı kodu; "MAE" = hata
      oranı (0-1 kaybı). İlk %10 (94 gün): 63 gün eğitim + 31 gün kalibrasyon. Yarım saatlik
      kayıt i → 1996-05-07 + 30 dk × i; gecikmeler gün cinsinden (1, 7, 30, U(1,30)).
      Veriye özgü (rapor "yalnız config değişir" diyor; dürüstçe yazılmalı): sınıflandırıcı,
      W_ref = şampiyonun eğitim penceresi (eğitimde mevsim yok), MAE_ref = W_cur'dan önceki
      örneklem dışı hata, G2 tabanı = çoğunluk sınıfı. Kalibrasyon: W_cur ∈ {7, 14, 21} gün,
      başlangıç eşikleri %100 alarm; seçilen W_cur = 14, τ_D = 0.41, τ_P = 0.33 (%0). W_cur = 7
      d = 7'de W_cur'da hiç etiket bırakmadığı için seçilmedi. 90 replay.

| Politika | d=1 | d=7 | d=30 | U(1,30) |
|---|---|---|---|---|
| P0 statik | 0.313 (0) | ← | ← | ← |
| P1 30 günde bir | **0.269** (28) | **0.274** (28) | **0.281** (28) | **0.278** (28) |
| P2 drift tetik | 0.293 (21) | 0.296 (21) | 0.299 (21) | 0.299 (21) |
| P3 LagGuard | 0.280 (12) | 0.279 (14) | 0.293 (9) | 0.283 (17) |
| P3−G kapısız | 0.277 (12) | 0.277 (15) | 0.307 (9) | 0.281 (16) |
| P4 d=0 | 0.278 (11) | ← | ← | ← |

      (hata oranı, 5 seed ortalaması; parantez: yeniden eğitim sayısı)

      **Bulgular (dürüst):**
      1. Burada drift gerçek ve güçlü: hiç eğitmemek (P0) en kötü (%31.3); her yeniden eğitim
         politikası P0'ı anlamlı biçimde geçiyor (5/5 seed, GA ve DM). Yuvacık'ın tersi.
      2. **H2:** P3, P2'den daha az eğitiyor (9–17 vs 21) ve hatası daha düşük (d=1, 7, U: 5/5
         seed anlamlı; d=30: GA 3/5, DM 2/5). Ama **gereksiz eğitim sayısı P3'te daha fazla**
         (d=1: 6.8 vs 5.0; d=7: 9.0 vs 7.2; U: 10.4 vs 8.6; yalnız d=30'da az) → H2'nin "daha az
         gereksiz eğitim" kısmı Electricity'de tutmuyor (kapı reddettikleri gereksiz sayılıyor).
      3. **En iyisi kör periyodik eğitim (P1)**; LagGuard ondan ~0.5 puan kötü ama yarı sayıda eğitiyor.
      4. Kapı burada yalnız d=30'da fark yaratıyor (P3 0.293 vs P3−G 0.307, 5/5); d=1, 7, U'da
         P3 ≈ P3−G. Yuvacık'ta kapı her gecikmede kazancın kaynağıydı → **sonuç veriye bağlı (10.6)**.
      5. Kredi kartı verisi (AutoDrift tekrarı) yapılmadı → raporda "planlanan çalışma".

### Gün 7 · 8 Ara (Sal) — Dağıtım + CI — **4 Ara'da yapıldı** (commit aca1dbd, ec35d4f)
- [x] GitHub Actions (`.github/workflows/ci.yml`): ruff + pytest + servis imajı derleme, her push'ta.
      Veri ve Airflow gerektiren testler CI'da atlanıyor (temiz klonda 81 geçti, 4 atlandı).
      İlk koşu yeşil: https://github.com/zynpranascn/LagGuard/actions/runs/47372863916
      Kalan 11 ruff uyarısı giderildi. GHCR'ye imaj gönderimi yapılmadı.
- [x] kind 3 düğüm (`k8s/kind-config.yaml`, kind v0.29, K8s v1.33): `k8s/serve.yaml` Deployment
      (readiness = model yüklendi, maxUnavailable 0) + NodePort (host :8001). Podlar modeli compose'daki
      MLflow'dan alıyor (`host.docker.internal:5000`), işlenmiş veri düğümlere salt-okunur bağlı.
- [x] Prometheus kümede (`observability/prometheus.yaml`, host :9091): podları K8s API'den buluyor,
      her kopya ayrı hedef. Grafana yapılmadı.
- [x] **Altyapı deneyleri (Tablo 25 / 27 / 32)** — `scripts/k8s_experiments.sh`, `scripts/loadtest.py`,
      `outputs/infra/*.jsonl`. Tek dizüstü (4 çekirdek): yük üreteci ve 3 düğüm aynı CPU'yu paylaşıyor.

| Gereksinim | Hedef | Ölçülen | Tuttu mu |
|---|---|---|---|
| PR1 tekrarlanabilirlik | CV < %1 | CV = 0 (5 koşu, `outputs/reproducibility.json`) | ✓ |
| PR2 tek istek gecikmesi | p95 ≤ 100 ms | p95 23–27 ms (1–8 kopya, tek istemci) | ✓ |
| PR3 drift kontrolü | ≤ 1 s | Yuvacık ort. 45 ms (p95 50), Electricity ort. 83 ms (p95 139) | ✓ |
| PR4 tam DAG | ≤ 15 dk | 50.5 s (`outputs/pipeline_duration.json`) | ✓ |
| PR5 geri alma (10 deneme) | ≤ 5 dk | 0.45–1.17 s (medyan 0.49 s), hatalı istek 0 / ~37 000 | ✓ |
| PR6 yanlış alarm | ≤ %5 | 2009 %2.5; 2010–11 %38–47 | ✗ |
| PR7 en çok kopyada kapasite | ≥ 50 istek/s | 117 istek/s (8 kopya) | ✓ |

      Ölçekleme (doygunluk yükü, kopya başına 8 istemci): 1 → 58, 2 → 96, 4 → 116, 8 → 117 istek/s.
      4 kopyadan sonra düz: darboğaz dizüstünün 4 çekirdeği (ölçekleme verimi 1→2: %83, 1→8: %25).
      Doygunlukta p95 242 ms (1 kopya) → 1197 ms (8 kopya), çünkü istemci sayısı da artıyor.
      **Geri alma ölçüsünün kapsamı:** süre, bozuk sürümün podu çöktüğü (görüldüğü) andan şampiyona
      dönüşün tamamlandığı ana kadar; bozuk sürüm hiç Ready olmadığı için eski podlar hizmeti hiç
      bırakmadı. Çöküşün fark edilmesine kadar geçen süre (~10–20 s, model yükleme denemesi) dahil değil.
      **Pod öldürme (3 deneme, 4 istemci, 60 s):** 13 308 istekten 1'i hatalı; 2 hazır kopyaya dönüş 9–12 s.
- [ ] Yapılmadı: veri hacmiyle ölçekleme (1/5/10/17 yıl, PR4), "WATCH sırasında denetleyici yeniden
      başlatma" (denetleyici replay'de çalışıyor, ayrı servis değil), küçültülmüş imaj (2.56 GB),
      G7'nin gecikme/hata ölçütlü kanaryası (yalnız "hazır olmayan sürüm trafik almaz" gösterildi).

---

## Ek işler — 5–8 Aralık (4 Ara'da kararlaştırıldı)
Kural: eski sonuçlar silinmez; her değişiklik "v2" olarak yanına konur. Eşikler yalnız 2009'da
ayarlanır, 2010–2023 sonuçlarına bakılarak ayar yapılmaz.

- [x] **A1 PR6 (yanlış alarm):** hedeften türetilen 7 özelliği drift hesabından çıkar + haftalık alt
      örneklem; 2009'da yeniden kalibre et, dondur; 90 replay yeniden (v2)
- [x] **A2 senaryolar:** v2 ile yeniden; ek olarak özellik bazlı tespit (S0 ile gün gün PSI karşılaştırması)

### A1/A2 sonuçları (v2, 4 Ara akşamı; `configs/yuvacik_v2.yaml`, `outputs/v2/`)
- **PR6 yine tutmadı:** 2010–11 yanlış alarm oranı v1 ile aynı (P0: %47,6; P2 %37; P3 %39–47).
- **Neden (teşhis, eşik değiştirilmedi):** alarm kuralı `D ≥ τ_D VEYA PSI_pred > τ_P`. 2010–11'de
  P0 için D tek başına %22,9, tahmin PSI'ı tek başına %43,8 kontrolde eşiği aşıyor. v2 yalnız D'yi
  değiştirdi (ortalama D 0,82 → 0,73), baskın bileşen PSI_pred olduğu için toplam oran değişmedi.
  Özellik düzeyinde yağış/kar/akım toplamları 2009'a göre 2010–11'de neredeyse her kontrolde PSI > 0,2
  (sapanca dışında). Yani 2009 → 2010–11 gerçek bir dağılım farkı; eşikler 2009'dan taşınmıyor.
- Politika sonuçları v1 ile pratikte aynı: P3 d7 MAE 0,0183 (26 eğitim) vs P2 0,0193 (103);
  P3 < P2 d7'de bootstrap 5/5, DM 3/5; P3-G kapısız P3'ten kötü (d1, d7'de 5/5); d30'da P3 ≈ P2.
- **Senaryolar, özellik bazlı tespit (yalnız v2 koşularında var):** S2 (akım birimi) 14–19 gün;
  S1 (sıcaklık +5) 138–227 gün; S4 (yavaş akım düşüşü) 82–178 gün; S3/S5 hedef/etiket tarafında
  olduğu için özellik sinyali yok (beklenen). Eylem farkı (S0'dan ilk farklı RETRAIN/ESCALATE):
  S5 P3 ~24 gün (ESCALATE), S2 P3 63 gün; P2 sabit takvimle eğittiği için 124–341 gün.
- Raporda: PR6 "karşılanmadı" + bu teşhis; olası çözüm (gelecek çalışma): çok yıllık referans
  dönemi veya PSI_pred'i mevsim/yıl etkisinden arındırma. Yeni eşik 2010–11'e bakılarak seçilmedi.
- [x] **B1 drift metrikleri Prometheus + Grafana paneli** (lagguard-monitor servisi; grafana imajı için izin)
      Sonuç (4 Ara gece): `src/monitoring/exporter.py` bir replay koşusunun haftalık kontrollerini
      2 sn'de bir yayımlar (D/τ_D, PSI_pred/τ_P, 14 özelliğin PSI'ı, MAE güncel/referans, etiket
      sayısı, eylem sayaçları); değerler deneyde hesaplananların aynısı, yeniden hesaplanmaz.
      kind'da `lagguard-monitor` + Prometheus + Grafana 12.1.1 (http://localhost:3000/d/lagguard,
      anonim salt okunur); panelde serving p95 gecikme ve istek/sn de var. Kurulum:
      `bash scripts/observability.sh`. Not: Docker Hub imajları `kind load docker-image` ile
      yüklenemiyor (çok platformlu) → tek platform arşiv + `kind load image-archive`.
      Ekran görüntüleri: LagGuard-ekran\grafana_*.jpg
- [x] **B2 replay DAG'ı** (Airflow, parametreli)
      Sonuç (5 Ara): `dags/replay_experiment.py`, elle tetiklenir; parametreler config, politikalar,
      gecikmeler, tohumlar, çıktı klasörü, senaryo, MLflow. plan_runs → run_replay (politika×gecikme×
      tohum başına eşlenmiş görev, en çok 2 paralel) → summarize (Tablo 28, H2, şekiller).
      Deneme: P0/P3/P4, d7, seed 42 → 2 dk 34 sn, başarılı; sonuçlar komut satırıyla aynı
      (P3 MAE 0,0183, 28 eğitim). İlk deneme başarısız oldu: Airflow imajındaki ortam eskiydi
      (`river` yoktu) → imaj yeniden derlendi (Sorun listesine: imaj bağımlılıkları kilit dosyasıyla
      birlikte yeniden derlenmeli). Ayrıca summarize'daki gecikme yedeği yalnız P0/P4'e
      sınırlandı (tam grid sonuçları değişmedi, kontrol edildi). Ekran: LagGuard-ekran\airflow_replay_dag.jpg
- [x] **B3 veri hacmiyle ölçekleme** (1/5/10/17 yıl, PR4)
      Sonuç (5 Ara, `scripts/scaling.py`, `outputs/infra/scaling.csv`, 3 tekrar medyanı): eğitim
      DAG'ının hesaplama kısmı (özellikler + ridge/XGBoost h=1,7,30 + tahmin, MLflow hariç)
      1 yıl (364 satır) 1,6 s; 3 yıl 1,5 s; 5 yıl 1,6 s; 10 yıl 2,7 s; 17 yıl (6 208 satır) 2,5 s;
      bellek ~305–310 MB. Doğrusal uyum ≈ 0,2 ms/satır + 1,5 s. Ölçülen DAG (50,5 s, 3 yıl) bu
      farkla düzeltilince 17 yıl için tahmini DAG süresi ~51,5 s → PR4 (≤ 15 dk) rahatça tutuyor;
      süreyi veri hacmi değil, sabit maliyetler (Airflow zamanlama, MLflow kaydı, xlsx okuma)
      belirliyor. Not: 17 yıllık değer tahmin (DAG 17 yılla uçtan uca koşturulmadı, kayıt
      defterine fazladan model yazmamak için).
- [x] **A3 kapı G6b** (90 günlük akıl sağlığı kontrolü), Tablo 29 iki kapıyla
      Tanım (`src/controller/gate.py`): aynı yeniden eğitim yöntemi son 90 etiketli tahmin olmadan
      uygulanır ("gölge" model); bu 90 günde şampiyondan kötü olmamalı (MAE_gölge ≤ MAE_şampiyon).
      Karar anında görünmeyen etiket kullanılmaz; pencere 90 ve tolerans 0 önceden sabitlendi,
      ayar yapılmadı. Varsayılan KAPALI (`retraining.sanity_window: null`).
      **Tablo 29 (`outputs/gate/table29.csv` vs `table29_g6b.csv`):** G1–G6 sonucu v1 ile birebir
      aynı (212/216 red). G6b ile 216/216 red (%100) ama iyi adaylardan (11 gerçekten iyi)
      kabul 2 → 0. Uyarı: bu deneyde şampiyon t anında eğitildiği için 90 günün ~60'ını görmüş;
      G6b burada replay'dekinden daha katı.
      **Replay (P3, v2 config, 5 tohum, `outputs/v2/replay_g6b`):** terfi d7 5,2 → 3,8; d30 9,4 → 4,0;
      U(1,30) 8,2 → 5,0. MAE d7 0,0183 → 0,0185; d30 0,0194 → 0,0199; U 0,0185 → 0,0186.
      Eşli test (G6b − G6): hiçbir tohumda iyileşme yok; kötüleşme bootstrap d7 2/5, d30 4/5,
      U 3/5 (DM medyan p: 0,26 / 0,018 / 0,018). "Sonraki 90 günde iyileştirmeyen terfi" d7'de
      2,0 → 2,2 (azalmadı), d30 3,8 → 2,0, U 4,4 → 3,4.
      **Sonuç:** G6b kötü modelleri tamamen durduruyor ama iyi terfileri de kesiyor; net etki
      olumsuz → önerilmez, rapora olumsuz sonuç olarak girer (kapı hassasiyet–seçicilik dengesi).
- [x] **A4 gereksiz eğitim iki tanımla** + H2 tartışması
      Yeniden koşturma yok; mevcut `events.csv`'lerden (`src/monitoring/unnecessary.py`,
      çıktı `<kök>/unnecessary_two_defs*.csv`, `h2_two_defs.csv`).
      **U1 (geniş, şimdiye kadarki Tablo 23):** kapı reddetti VEYA yeni model sonraki 90 günde
      eskisinden iyi değil. **U2 (ihtiyaç):** yeni model sonraki 90 günde eskisinden iyi değil
      (kapı kararı hesaba girmez → tetikleyici gerçekten gerektiğinde mi çalıştı?).
      Ek: boşa terfi (terfi etti ama iyi değil), kaçan kazanç (reddedildi ama iyiydi).
      90 günlük sonuç yalnız değerlendirme ölçüsü, karara girmez.
      **Yuvacık (v1, 5 tohum, ortalama):** P2 d7: 100,6 eğitim, U1 = U2 = 48,0, boşa terfi 48,0.
      P3 d7: 24,8 eğitim, U1 21,8, U2 12,8, boşa terfi 2,2, kaçan kazanç 9,0. P3 < P2 her iki
      tanımla: U1 19/20, U2 20/20 tohum×gecikme (v2: U1 19/20, U2 20/20).
      Ama eğitim başına oran: U2 P3 %48–57 vs P2 %47–48 → P3'ün tetikleyicisi eğitim başına
      daha isabetli değil; daha az gereksiz eğitim, daha az eğitimden geliyor. Kapı boşa terfiyi
      ~48'den ~2'ye indiriyor ama 6–20 faydalı modeli de engelliyor (kaçan kazanç).
      **Electricity:** U1 ile P3 P2'den az değil (4/20; ör. d7 9,0 vs 7,2), U2 ile az (18/20;
      d7 5,0 vs 7,2). Yani "Electricity'de H2 tutmuyor" bulgusu (Gün 6b) tanıma bağlı: farkı
      kapının reddettikleri yaratıyor.
      **H2 tartışması:** "Daha az gereksiz eğitim" iddiası U2 (ihtiyaç) tanımıyla iki veride de
      tutuyor, U1 ile yalnız Yuvacık'ta. Raporda iki tanım birlikte verilmeli; U1 kapılı
      politikayı her ret için cezalandırıyor. Eğitim başına isabet artmadığı için kazanç
      "daha akıllı tetikleme"den değil, daha seyrek tetikleme + kapıdan.
- [x] **B4 G7 kanarya** (Prometheus'tan p95 / hata oranı, otomatik geri alma; 10 bozuk + 10 sağlam)
      Kurulum (6 Ara, `scripts/canary.py`, kural `src/controller/canary.py`, çıktı
      `outputs/infra/canary.jsonl`): yeni sürüm 1 kanarya pod'u olarak 2 kararlı pod'un yanına
      konur (aynı Service, trafiğin ~1/3'ü); 4 istemci sürekli yük. 5 sn'de bir Prometheus'tan
      kanaryanın hata oranı ve p95'i okunur. Kural (deneyden önce sabit): hata > %1 VEYA
      p95 > max(100 ms [PR2], 1,5 × kararlı p95) → kanarya silinir (otomatik geri alma);
      60 sn ihlal yoksa terfi. En az 30 kanarya isteği görülmeden karar verilmez.
      Bozuk sürümler hazır olur ama hatalıdır (servise yalnız deney için eklenen
      FAULT_LATENCY_MS=300 / FAULT_ERROR_RATE=0,10; varsayılan kapalı) — hazır olma
      kontrolünün yakalayamadığı tür. Sıra sabit tohumla karıştırıldı.
      **Sonuç (20 sürüm):** 10/10 bozuk sürüm geri alındı (5 gecikme, 5 hata); karar ~10 sn,
      kanaryanın silinmesi 2,0–3,5 s. 9/10 sağlam sürüm terfi etti; **1 yanlış geri alma**
      (r17: ilk 15 sn'lik pencerede p95 152 ms > sınır 144 ms; soğuk başlangıç gecikmesi).
      Doğruluk 19/20. Kullanıcıya yansıyan hata: hata enjekte edilen sürümlerde geri almaya
      kadar 23–40 başarısız istek (~1 000 isteğin %2–4'ü), gecikme sürümlerinde 0–1; sağlam
      sürümlerde 0. Eşik sonuçlara bakılarak değiştirilmedi. Not: p95 histogram kovalarından
      kestirildiği için kaba (ör. gecikme sürümlerinde 487,5 ms = 0,25–0,5 kovası);
      olası iyileştirme (gelecek çalışma): ilk karar için daha uzun pencere / ısınma süresi.
      Önceki PR5 denemesi (yüklenemeyen model → pod hazır olmuyor) ayrı ve geçerli.
- [x] **B8 Electricity DVC:** `data/raw.dvc` 2 → 3 dosya (electricity.arff eklendi, md5
      154c2ff0…, 6,75 MB); `dvc push` ile yerel depoya gönderildi, önbellek ve depo eşit.
      Git'e yalnız `.dvc` özeti girer, veri girmez.
- [x] **B6 küçük imaj** (`Dockerfile.slim`, `requirements-serve.in/.txt`,
      `scripts/serve_requirements.py`): yalnız servis + izleme paketleri, sürümler uv.lock'tan
      birebir (162 → 56 paket; tam mlflow yerine mlflow-skinny; dvc, river, psycopg2, openpyxl
      yok), iki aşamalı derleme. **Boyut 2,59 GB → 1,06 GB (−%59).** kind'da denendi: model
      kayıt defterinden yüklendi, aynı tahmin (2015-06-01 → 0,993075, aynı özellik özeti),
      geçiş 16 s. Yük testi (`outputs/infra/slim_loadtest.jsonl`): tek istemci p95 22,2 vs
      22,5 ms; 16 istemci 106,6 vs 106,3 istek/sn — performans aynı. Küme varsayılanı şimdilik
      `lagguard-serve:local` olarak bırakıldı (önceki tüm ölçümler onunla).
- [x] **B7 GHCR** (kullanıcı onayı 6 Ara): CI'a `publish` işi eklendi; main'e her push'ta
      testler geçerse `Dockerfile.slim` imajı derlenir, içe aktarma testi yapılır ve
      `ghcr.io/zynpranascn/lagguard-serve:<commit>` + `:latest` olarak yayımlanır. Kimlik
      doğrulama işin kendi GITHUB_TOKEN'ı ile (kişisel token yok). İmajda yalnız kod, config ve
      şema var; veri ve model yok (model başlangıçta MLflow'dan yüklenir).
- [ ] *Vakit kalırsa:* B5 kredi kartı / AutoDrift tekrarı (kullanıcı kararı: şimdilik ertelendi)
- Yapılmayacak: gerçek üniversite kümesi (erişim yok), ayrı denetleyici servisi

### HPA + CD + FR6 (10 Ara gece; commit 31d6588, e2a39ea, 34210ca)
- HPA (`k8s/hpa.yaml`, metrics-server `k8s/metrics-server.yaml`, kind için --kubelet-insecure-tls, kullanıcı onayıyla):
  2→4 kopya 33 s, →7 50 s, →8 95 s; 8 hazır 122 s. Throughput 69 → 120–126 req/s. Yük bitince 4'e 86 s,
  2'ye 118 s. 33.057 istekten 1 hata. 24 istemcide p95 420–450 ms (laptop CPU sınırı). `outputs/infra/hpa.jsonl`.
- CD (`scripts/cd_agent.py`, pull-based): GHCR digest'i 30 s'de bir okunur → pull + kind load → G7 canary
  (2 istemci) → `kubectl set image`. Sürüm 1 (31d6588): fetch 215 s, toplam 371 s, canary 1.552 istek, hata 0.
  Sürüm 2 (34210ca, CI katman önbelleği): build 17 s, fetch 26 s, canary 61 s; push → tüm trafik 3 dk 35 s.
  `outputs/infra/cd.jsonl`.
- FR6: e2a39ea (bilerek bozuk test) → test job failure, publish skipped; 34210ca ile geri alındı.
- I30: yeniden başlatmadan sonra kind düğüm IP'leri karıştı → sıralı yeniden başlatma; `demo_check.sh` otomatik onarıyor.
- Rapor: `final_draft_v2.docx` (Şekil 10 = HPA, Elektrik Şekil 11 oldu; Tablo 18/21/25/31 güncel;
  eski "will be" cümleleri ve kapak tarihi düzeltildi). Gereksinimler: 14 tam, 3 kısmi, 1 yok (PR6).

## Kapanış — 9–10 Aralık

### Gün 8 · 9 Ara (Çar) — Rapor + demo
- [ ] Rapor düzeltmeleri: 6.5 yarım cümle, 6.6 / Tablo 18, H1, başlık stilleri, 2.5 numarası, yazım
- [ ] Tablo 26: gerçek baseline sonuçları; Tablo 27: gerçekleşen pipeline özellikleri
- [ ] Yapılmayan deneyler → "planlanan / gelecek çalışma" diliyle
- [ ] Demo senaryosu (5 dk): DAG çalıştır → MLflow → `/predict` → replay grafiği
- [ ] Yedek: demo videosu / ekran görüntüleri

### 10 Ara (Per) — Teslim
- [ ] Son kontrol, PDF/DOCX, repo linki, teslim

---

## Olası problemler ve çözümler

| # | Problem | Belirti | Önlem / Çözüm |
|---|---------|---------|---------------|
| 1 | **Yavaş / kopan internet** | İndirme saatler sürüyor | Büyük indirmeleri (Docker ~600 MB, Airflow imajları ~1.5 GB) okul/kafe Wi-Fi'ına veya geceye koy. `uv` önbelleği yeniden indirmez. Docker kurulumu için BITS ile kaldığı yerden devam. |
| 2 | **Docker Desktop kurulamıyor / WSL entegrasyonu bozuk** | `docker` komutu yok, motor başlamıyor | Alternatif: Ubuntu içine doğrudan Docker Engine (`apt install docker.io`). O da olmazsa Airflow `pip`/`uv` ile standalone (`airflow standalone`) — konteynersiz. |
| 3 | **Bellek yetmiyor** (WSL şu an 7.7 GB görüyor) | Airflow konteynerleri çöküyor, sistem donuyor | `.wslconfig` ile WSL'e 10 GB; Chrome sekmelerini azalt; Airflow LocalExecutor, webserver tek worker; MLflow + Airflow aynı Postgres; aynı anda kind çalıştırma. Gerekirse Airflow standalone. |
| 4 | **Airflow kurulumu zaman yiyor** | 4. gün akşamı hâlâ çalışmıyor | Kod Airflow'a bağımlı değil (`src/` fonksiyonları düz Python). Yedek: DAG'ın aynısını yapan `make pipeline` / Python betiği + Airflow DAG dosyası "hazır ama yerelde standalone ile gösterildi". |
| 5 | **Smart App Control bir aracı engelliyor** | "Bad Image" / 0xc0e90002 | Her şeyi Windows yerine WSL Ubuntu içinde çalıştır (Git Bash örneğindeki gibi). SAC'ı kapatma (geri alınamaz). |
| 6 | **Model sonuçları kötü** | XGBoost persistence'ı geçemiyor | Bu da bir sonuç: dürüstçe raporlanır. Hızlı düzeltmeler: delta hedefi (zaten), daha az özellik, Ridge'i ana model yapmak. Ayar çalışmasına zaman harcanmaz. |
| 7 | **Veri sorunları** (yeni aykırı değer, eksik gün) | Doğrulama kritik hata veriyor | Kritik kuralı veri gerçeğine göre gözden geçir, kararı şemaya yaz (kodda değil); raporda "veri kalitesi bulgusu" olarak geçer. Gerekirse kaynak olarak "düzenli veri" sayfası. |
| 8 | **kind / Kubernetes çalışmıyor** | Küme açılmıyor, imaj yüklenmiyor | Opsiyonel zaten. Yedek: `docker compose` ile servis + manifest dosyaları repoda "hazır" olarak; raporda dürüstçe belirtilir. |
| 9 | **LagGuard yetişmiyor** | 7 Aralık akşamı bitmedi | Midterm için gerekmiyor: tasarım raporda var. Sistemde P0/P1 replay + drift alarmları gösterilir; LagGuard final teslimine kalır. |
| 10 | **Bilgisayar / WSL bozulursa** | Ubuntu açılmıyor | Her gün GitHub'a push. Veri `Downloads`'ta da duruyor. Yeniden kurulum: `wsl --install` + `uv sync` (~30 dk iyi internetle). |
| 11 | **Hastalık / başka sınav** | Bir gün kayıp | Gün 6–7 tampon; önce onlar kesilir. Çekirdek 5 gün + rapor günü korunur. |
| 12 | **Rapor son güne sıkışır** | 9 Aralık'ta hem kod hem rapor | Rapor düzeltme listesi şimdiden hazır (yukarıda); 9 Aralık'ta kod yazılmaz, yalnızca rapor + demo. |

---

## Günlük rutin
1. Güne başlarken: `git pull`, `uv run pytest`
2. Gün sonunda: testler yeşil → commit → push → bu dosyada kutucukları işaretle
3. Her deney: MLflow'a kayıtlı, config + seed belli → raporda tekrarlanabilir
