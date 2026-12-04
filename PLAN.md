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

### Gün 7 · 8 Ara (Sal) — Dağıtım + CI
- [ ] GitHub Actions: ruff + pytest (+ isteğe bağlı GHCR'ye imaj)
- [ ] kind kümesinde servis (Deployment + Service)
- [ ] Prometheus `/metrics` (istek sayısı, gecikme, tahmin dağılımı)

---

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
