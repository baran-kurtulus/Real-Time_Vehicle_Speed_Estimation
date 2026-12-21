# Perspektif Dönüşümü (Homografi) ve Çoklu Nesne Takibi Tabanlı Gerçek Zamanlı Araç Hız Tahmini ve İhlal Tespit Sistemi

Sabit bir trafik kamerasının görüntüsünden araçları tespit edip izleyen, her aracın hızını
homografi ile metrik düzlemde ölçen ve hız sınırını aşan araçları kaydeden gerçek zamanlı bir sistem.
Yüksek lisans dersi projesidir; değerlendirme, radar (endüktif döngü) ölçümleriyle etiketlenmiş
açık bir veri seti üzerinde yapılmıştır.

```
video ─► YOLO11 (tespit) ─► BoT-SORT (takip) ─► kutu alt-orta noktası ─► şerit homografisi (piksel → metre)
      ─► ölçüm bölgesinde doğrusal regresyon (hız) ─► ihlal kuralı (limit + tolerans) ─► SQLite + kanıt görüntüsü
```

## Sonuçlar

Protokol: tüm ayarlar (şerit başına ölçek çarpanı dahil) **yalnız Set04** üzerinde yapıldı;
**Set05 test kümesi** olarak hiçbir ayarda kullanılmadı. Ölçüt, Luvizon vd. (2017) ile aynıdır:
hatası ABD standardındaki **[−3, +2] km/h** aralığında kalan araçların yüzdesi.

| Küme | Araç | [−3,+2] içinde | Ortalama hata | Std | MAE |
|---|---|---|---|---|---|
| Set04 (ayar) | 298 | %96,3 | +0,04 km/h | 1,06 | 0,76 |
| **Set05 (test)** | **779** | **%96,3** [%94,9–97,6] | **+0,12** | **1,03** | **0,71** |
| Luvizon vd. 2017, Set05 | 734 | %96,0 | −0,5 | 1,36 | – |

Köşeli parantez: bootstrap %95 güven aralığı. Makalenin sonucu bu aralığın içindedir; yani doğruluk
**karşılaştırılabilir**, hata dağılımı daha dardır. İki çalışmanın değerlendirdiği araç alt kümeleri
birebir aynı değildir (makale 734 "geçerli" aracı raporlar; burada hız tahmini üretilen 779 araç).

Uçtan uca hız (çözme + tespit + takip + hız + ihlal): RTX 5060 Ti üzerinde 51 FPS (video 30,15 FPS);
ayrıntı için `experiments/ablation/fps.md`.

**İhlal tespiti** (Set05, varsayımsal 50 km/h limit, 143 gerçek ihlalci): kesinlik ve duyarlılık %88,1.
+2 km/h toleransla kesinlik %98,9, duyarlılık %64,3. Hatalı kararlar limite medyan 0,67 km/h uzaklıktaki
araçlarda toplanır. Sahadaki gerçek limit (60 km/h) için Set05'te yalnız 8 ihlalci vardır; bu yüzden
deneylerde 40–60 km/h limit taraması da kullanılır.

### Ablasyondan öne çıkanlar (Set05)

| Değişiklik | [−3,+2] içinde |
|---|---|
| Temel sistem | %96,3 |
| Referans nokta: kutu merkezi (düzeltmesiz / Set04'te düzeltmeli) | %2,4 / %85,1 |
| Şerit başına düzeltme yerine: düzeltme yok / tek genel çarpan | %90,4 / %94,4 |
| Ölçüm bölgesi yerine izin tamamı | %93,7 (std 2,67) |
| Hız yöntemi: Savitzky–Golay / uç noktalar / ardışık fark medyanı | %95,8 / %93,5 / %82,7 |
| Kare atlatma: 15 / 10 / 6 FPS | %95,6 / %96,5 / %91,6 |
| İzleyici: ByteTrack (kapsam %91,6) / OC-SORT (std 1,54) | %95,3 / %95,5 |
| Tespit modeli: YOLO11n / YOLO11m | %86,9 / %96,7 |
| Giriş boyutu 960 yerine 640 | %94,3 |

Tüm tablolar `tools/ablation.py` ile, aşama bazlı FPS tablosu `tools/benchmark_fps.py` ile üretilir
(`experiments/ablation/`).

Başlıca bulgular:

- **Yer temas noktası belirleyicidir.** Homografi yalnız yer düzlemindeki noktalar için geçerlidir;
  kutunun alt-orta noktası bu varsayıma uyar, kutu merkezi (~1 m yükseklik) uymaz.
- **Radar, döngü dedektörlerinin bulunduğu ölçüm bölgesinde ölçer.** Hız izin tamamından hesaplanırsa
  trafik ışığında yavaşlayan araçlarda hata −10 km/h'ye çıkar; ölçüm bölgesinde bu araçlar da doğru ölçülür.
- **Şerit başına küçük bir ölçek düzeltmesi** (1,046 / 1,049 / 1,023) gerekir; makaledeki plaka
  yüksekliği katsayılarının (0,97 / 0,93 / 0,90) bu yöntemdeki karşılığıdır.

## Veri seti

D. C. Luvizon, B. T. Nassu, R. Minetto, *"A Video-Based System for Vehicle Speed Measurement in Urban
Roadways"*, IEEE Transactions on Intelligent Transportation Systems, 18(6):1393–1404, 2017.
DOI: [10.1109/TITS.2016.2606369](https://doi.org/10.1109/TITS.2016.2606369)

- Sabit kamera, 5,5 m yükseklik, arkadan görüş, 3 şerit (şerit 1 en solda), 1920×1080, **30,15 FPS**.
- Yer gerçekliği: Inmetro onaylı endüktif döngü ölçer; XML'de plaka kutusu, şerit, motosiklet,
  trafik ışığı (`sema`) bilgisi ve radar hızı.
- Kullanılan videolar: `Set04_video01` (yağmur/gürültü, 19 744 kare, 317 hızlı araç) ve
  `Set05_video01` (aydınlatma/bulanıklık, 36 254 kare, 795 hızlı araç).

Veri bu repoda **yoktur** (boyut ve lisans). Dosyalar `Datas/` klasörüne şu adlarla konmalıdır:

```
Datas/Set04_video01.h264   Datas/Set04_video01.xml
Datas/Set05_video01.h264   Datas/Set05_video01.xml
```

Ham `.h264` dosyalarında FPS bilgisi yoktur; OpenCV yanlış olarak 25 FPS bildirir. Bu nedenle FPS
`config/default.yaml` içinde 30,15 olarak sabittir.

Kalibrasyon (şerit başına homografiler ve şerit/ölçüm bölgeleri), yazarların
[vehicle-dsm](https://github.com/dluvizon/vehicle-dsm) reposundan (MIT lisansı) alınmıştır:
`config/cameras/source/`. Orijinal matrisler görüntüyü 60 piksel = 1 m ölçekli bir düzleme taşır;
`tools/import_luvizon_calib.py` bunları metre cinsinden `config/cameras/utfpr.yaml` dosyasına çevirir.
Kalibrasyonun bu videolara uyduğu şerit çizgisi örtüşmesi, kuşbakışı geometri ve radar hızlarıyla doğrulanmıştır.

## Kurulum

Gereksinimler: Windows/Linux, NVIDIA GPU (RTX 50 serisi için CUDA 12.8 tekerlekleri kullanılır), [uv](https://docs.astral.sh/uv/).

```powershell
powershell -ExecutionPolicy Bypass -File tools\setup_env.ps1
```

Script uv'yi kurar, Python 3.12'yi indirir, `.venv` ortamını oluşturur (`uv sync`) ve PyTorch/CUDA,
OpenCV, Ultralytics sürümlerini doğrular. Elle kurulum: `uv sync`.

Model ağırlıkları `models/` altına konur (repoda yoktur), örneğin:

```powershell
curl.exe -L -o models\yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
```

## Kullanım

Tüm komutlar proje kökünden çalıştırılır; ayarlar `config/default.yaml` dosyasındadır.

**Canlı demo** (kutular, km/h etiketleri, ihlal uyarısı; `q` ile çıkış):

```powershell
.venv\Scripts\python.exe tools\run_pipeline.py Datas\Set05_video01.h264 --show --limit 50
```

**Açıklamalı video ve ihlal kaydı**:

```powershell
.venv\Scripts\python.exe tools\run_pipeline.py Datas\Set05_video01.h264 --frames 1800 --limit 50 --save experiments\pipeline\Set05.mp4 --anonymize
```

İhlaller `experiments/violations/events.db` (SQLite) dosyasına, kanıt kırpıntıları
`experiments/violations/evidence/` klasörüne yazılır. `--anonymize` plaka bölgesini bulanıklaştırır.

**Değerlendirme** (önce iz önbelleği üretilir, sonraki adımlar GPU gerektirmez):

```powershell
.venv\Scripts\python.exe tools\track_demo.py Datas\Set05_video01.h264 --frames 99999999 --no-video
.venv\Scripts\python.exe tools\evaluate_speed.py --sets Set05 --save experiments\speed\Set05_final.csv
.venv\Scripts\python.exe tools\evaluate_violations.py experiments\speed\Set05_final.csv --plot experiments\violations\pr_Set05.png
.venv\Scripts\python.exe tools\plot_results.py experiments\speed\Set05_final.csv
.venv\Scripts\python.exe tools\ablation.py --study yontem duzeltme nokta fps parametre izleyici
.venv\Scripts\python.exe tools\speed_profile.py --sets Set04 --plot experiments\speed\profile_Set04.png
```

**Testler**:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## Proje yapısı

```
config/
  default.yaml               pipeline ayarları (model, izleyici, hız, ihlal)
  cameras/utfpr.yaml         şerit başına homografi + şerit/ölçüm bölgeleri (metre)
  cameras/source/            vehicle-dsm orijinal kalibrasyon dosyaları ve MIT lisansı
  trackers/botsort_static.yaml
src/vse/
  io/            video okuma (sabit FPS ile zaman damgası), XML yer gerçekliği
  tracking/      YOLO11 + Ultralytics izleyicileri (sınıftan bağımsız)
  calibration/   homografi hesaplama/uygulama, şerit atama, YAML G/Ç
  speed/         iz geçmişi, hız yöntemleri, çevrim içi ve nihai hız
  violations/    eşik, histerezisli çevrim içi uyarı, nihai karar
  storage/       SQLite olay kaydı, kanıt görüntüsü, anonimleştirme
  eval/          yer gerçekliği eşleştirme, hız ve ihlal metrikleri
  config.py      YAML -> modül yapılandırmaları
tools/           demo, değerlendirme, ablasyon, grafik ve kurulum scriptleri
tests/           birim testleri
```

Repoda bulunmayanlar (`.gitignore`): `Datas/`, `models/*.pt`, `experiments/` (iz önbellekleri, videolar,
grafikler, ihlal veritabanı) ve telifli makale PDF'i (`docs/papers/`).

## Yöntem özeti

1. **Tespit ve takip:** YOLO11s (COCO araba, motosiklet, otobüs, kamyon; imgsz 960) + BoT-SORT
   (kamera sabit olduğundan global hareket telafisi kapalı). Takip sınıftan bağımsızdır; YOLO aynı aracı
   karede "car", diğerinde "truck" diyebildiği için sınıf yalnız raporlama içindir.
2. **Ölçüm noktası:** kutunun alt-orta noktası (yer temas yaklaşımı). Alt, sol ya da sağ kenara değen
   (kesik) kutular hız hesabına girmez; üst kenar serbesttir (çıkan aracın alt kenarı hâlâ geçerlidir).
3. **Metrik dönüşüm:** iz, noktalarının çoğunluğunun düştüğü şeride atanır ve tüm noktaları o şeridin
   homografisiyle metreye taşınır.
4. **Hız:** ölçüm bölgesindeki noktalara x(t), y(t) doğrusal uyumu, hız = eğim vektörünün büyüklüğü;
   artık tabanlı aykırı değer ayıklama; şerit başına ölçek çarpanı. Ekrandaki değer son 1 s'lik pencereden,
   kayıttaki değer iz bitince ölçüm bölgesinin tamamından hesaplanır.
5. **İhlal:** nihai hız > limit + tolerans. Ekrandaki uyarı için 5 ardışık aşım gerekir (histerezis).

## Gizlilik

Videolarda plakalar okunabilir (kişisel veri; KVKK). Videolar, kanıt görüntüleri ve deney çıktıları
repoya alınmaz. Rapor ve sunumdaki görsellerde `--anonymize` kullanılmalı ya da plakalar ayrıca
bulanıklaştırılmalıdır.

## Atıf ve lisans

- Veri seti ve kalibrasyon: Luvizon, Nassu, Minetto (2017), yukarıdaki makale; kalibrasyon dosyaları
  © 2018 Diogo Luvizon, MIT lisansı (`config/cameras/source/LICENSE-vehicle-dsm.md`).
- Tespit ve takip: [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
