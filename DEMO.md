# LagGuard — Demo akışı (yaklaşık 12 dakika)

## Demodan 15 dakika önce

1. Windows'ta **Docker Desktop**'ı aç, "Engine running" yazısını bekle.
2. Ubuntu terminalinde:

```bash
cd ~/lagguard
bash scripts/demo_check.sh      # ~2,5 dk; sonunda "All checks passed" görmelisin
```

3. Tarayıcıda şu sekmeleri önceden aç:
   - Airflow: http://localhost:8080 (airflow / airflow)
   - MLflow: http://localhost:5000
   - Grafana: http://localhost:3000/d/lagguard
   - Servis: http://localhost:8001/docs
4. Raporu (final_draft.docx) Şekil 8'in olduğu sayfada aç.

Kontrol başarısız olursa betik ne yapacağını yazar. Küme silinmişse yeniden kurulumu
yaklaşık 5 dakika sürer.

## Akış

| # | Süre | Ne gösterilir | Ne söylenir |
|---|---|---|---|
| 1 | 1 dk | Rapor, Şekil 1–2 | Sorun: etiketler geç geliyor (doluluk tahmini ancak h gün sonra doğrulanıyor). LagGuard, drift + etiket kapsamı + etiketli hata ile NO-OP / WATCH / RETRAIN / ESCALATE kararı veriyor. |
| 2 | 2 dk | Airflow → `ingest_and_validate` | Önceki yeşil koşu: sensor → ayrıştırma → doğrulama → DVC → (asset) → eğitim → kayıt. Ardından bozuk dosyayla canlı tetikleme (aşağıdaki komut) → kırmızı, eğitim başlamıyor (FR3). |
| 3 | 1 dk | MLflow → Models → reservoir | `@champion` v1; etiketler: veri MD5, Git commit, config (FR4, FR11). |
| 4 | 1,5 dk | Terminal + http://localhost:8001/docs | 3 düğümlü kind kümesi, 2 kopya; canlı tahmin ve `/model-info`. |
| 5 | 2 dk | Grafana | Replay'den drift skoru D ve τ_D, tahmin PSI'ı ve τ_P, eylem sayaçları, etiketli MAE, servisin p95 gecikmesi. |
| 6 | 1,5 dk | Terminal: canary | Hatalı bir sürüm canary olarak çıkıyor; Prometheus hata oranını görüyor, ~10 s'de otomatik geri alınıyor (G7). |
| 7 | 2 dk | Şekil 8–9, Tablo 28b | P3, P2'den 2–6 kat az eğitiyor ve d = 1, 7, U(1,30)'da daha iyi; kazanç kapıdan geliyor; hiçbir politika statik modeli geçmiyor. |
| 8 | 1 dk | Tablo 31 | Dürüst sınırlar: PR6 (yanlış alarm) tutmadı, çünkü eşikler 2009'dan sonraki yıllara taşınmadı. Kredi kartı deneyi yapılmadı. |

## Canlı komutlar

```bash
cd ~/lagguard

# 2) bozuk teslim: doğrulama kırmızı, eğitim tetiklenmez
docker compose exec airflow-scheduler airflow dags trigger ingest_and_validate \
  -c "{\"source\": \"$PWD/data/demo/broken_synthetic.xlsx\"}"

# 4) Kubernetes ve tahmin
kubectl get nodes
kubectl get pods -l app=lagguard-serve
curl -s -X POST localhost:8001/predict -H 'content-type: application/json' -d '{"origin":"2015-06-01"}'
curl -s localhost:8001/model-info

# 6) canary: ilk 2 sürüm hatalı (%10 hata) -> ikisi de ~10 s'de geri alınır (~1 dk)
PYTHONPATH=. uv run python scripts/canary.py --only 2 --out /tmp/demo_canary.jsonl
```

Not: Gerçek veriyle `ingest_and_validate`'i yeniden tetikleme. Eğitim ve kayıt da çalışır ve
kayıt defterine yeni bir model sürümü ekler. Yeşil koşuyu Airflow'daki geçmiş koşudan göster.

## Demodan sonra

```bash
docker compose --profile serve down   # veritabanı korunur
```
