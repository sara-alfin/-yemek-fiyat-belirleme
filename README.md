# SmartMeal-YOLOv8 — Yemeklerin Makine Öğrenmesi Yardımıyla Fiyatlarının Belirlenmesi

**Program Kodu:** 1001
**Proje No:** 115M001

**Proje Yürütücüsü:** Bürşa KARADUMAN

**Danışman:** Prof. Dr. Orhan KESEMEN

**Bursiyerler:**
- Seda Nur VİNÇOĞLU
- Sara ALFİN
- Bürşa KARADUMAN

*Ocak 2017, Ankara*

---

## Önsöz

Önerilen projede, toplu yemek veren kuruluşlarda sırayla yemeklerini alan müşterilerin aldıkları farklı yemeklerin fiyatlandırılması için tezgâhın sonunda bulunan kasiyerin hesap yapması, müşterilerin beklemesine ve kasa önünde birikmesine neden olmaktadır. Öte yandan yoğun bir müşteri kitlesi olması çoğu zaman kasiyerin yanlış hesaplama yapmasına neden olmaktadır.

Projemizde güncel makalelerde bulunan yöntemlerden farklı olarak yeni bir veri seti ve yeni bir yazılım kütüphanesi oluşturulmuştur. Görüntülerin bölütlenmesinde yönsel kümeleme yaklaşımı, nesnelerin algılanmasında görüntü işleme teknikleri ve bu nesnelerin sınıflandırılması için CNN makine öğrenmesi yöntemleri tercih edilmiştir.

Yapılan projede, kendi veri setimizi kullanarak yemeklerini alan müşterilerin aldıkları yemeklerin fiyatının CNN makine öğrenmesi yöntemini kullanarak belirlenmesi sağlanmıştır.

## Proje Hakkında

Projemiz, toplu yemek veren kuruluşlarda makine öğrenmesi yardımıyla yemekleri algılayıp fiyatlarının belirlenmesini amaçlar. Toplu yemek veren kuruluşlarda yemekler müşteriler tarafından seçilerek tepsiye alınır; tepsideki yemeklerin fiyatları tezgâhın sonundaki bir kasiyer tarafından tek tek hesaplanıp aynı zamanda ödeme işlemi gerçekleştirilir. Bu durum, müşteri yoğunluğunda sırada bekleyen diğer müşteriler için zaman kaybına, aynı zamanda kasiyerin iş gücünün artmasına sebep olabilir. Ayrıca müşteri yoğunluğundan ötürü kasiyerin yanlış hesap yapması da olası bir sonuçtur.

Bu nedenle hem müşterilerin zaman kaybını azaltmak hem de kasiyerin iş gücünü hafifleterek yanlış hesap yapmasının önüne geçmek için bu proje geliştirilmiştir. Proje, kasaya gelen müşterinin tepsisindeki yemekleri makine öğrenmesi kullanarak tek tek algılar, ardından algılanan yemeklerin adedine göre bir fiyat belirleyerek tepsinin toplam fiyatını gösterir. Bu sayede hesaplama hatası olmadan, hem zamandan hem de iş gücünden tasarruf edilerek müşteri memnuniyeti sağlanmış olur.

## Veri Seti

> Due to privacy and ownership considerations, the dataset used in this project is not publicly available. Researchers interested in reproducing the study may create their own annotated cafeteria-food dataset following the methodology described in this repository.

```
dataset/
└── Private Dataset (Not Publicly Available)
```

Metodoloji özeti: Karadeniz Teknik Üniversitesi Personel Yemekhanesi'nde iki hafta boyunca her gün farklı yemeklerin fotoğrafları çekilerek 218 fotoğraftan oluşan bir veri seti oluşturulmuştur. Her fotoğraftaki her bir nesne **labelImg** uygulamasıyla etiketlenmiş, ardından merkez/en/boy ölçüleri XML'den YOLO TXT formatına dönüştürülmüştür (`src/XML_to_Yolo_txt.py`). Veriler `train` (174 görüntü) ve `valid` (44 görüntü) olarak ikiye ayrılmıştır.

![Veri seti klasör yapısı](docs/image1.png)

Sınıflar (32 adet) ve dosya yolu `yemek.yaml` içinde tanımlanır:

<details>
<summary>Sınıf listesini göster</summary>

- Cacık
- Mercimek çorbası
- Pilav
- Lazanya
- Kuru fasulye
- Yoğurt
- Tavuk sote
- Orman kebabı
- Pilav üstü kuru fasulye
- Şehriyeli tavuk çorbası
- Pilav ve musakka
- Musakka
- Tavuk kavurma
- Somon buğlama
- Salata
- Pilav ve tavuk kavurma
- Pilav ve tavuk sote
- Pilav ve orman kebabı
- Tavuk bonfile
- Ezogelin çorbası
- İzmir köftesi
- Mantarlı et kavurma
- Nohut
- Pilav ve mantarlı et kavurma
- Pilav ve nohut
- Sebzeli kebap
- Fırın makarna
- Ayran
- Pilav ve sebzeli kebap
- Biber dolması
- Güveç
- Pilav ve güveç

</details>

## Model Eğitimi

`train` verileri kullanılarak `valid` verileri üzerinde tahmin yapılması hedeflenmiştir. Bunun için farklı **YOLOv8** modelleri eğitilerek karşılaştırma yapılmıştır (`imgsz=1280`, `batch=8`, `data=yemek.yaml`):

- **YOLOv8n (Nano)** — 50 epoch hedeflendi; bu koşu değerlendirme aşamasına ulaşmadan durmuş (bkz. `results/yolov8n/`, ağırlık dosyası yok)
- **YOLOv8s (Small)** — 50 epoch tamamlandı, ~3,5 sa
- **YOLOv8l (Large)** — bazı aksaklıklar nedeniyle 50 yerine **38 epoch**'ta durduruldu, ~21 sa

Ortak eğitim parametreleri (`src/train.py`, YOLOv8n örneği):

![Eğitim parametreleri](docs/image2.png)

| Parametre | Açıklama |
|---|---|
| `model` | Kullanılmak istenen model |
| `imgsz` | Görüntü boyutu (varsayılan çözünürlük 640) |
| `data` | Veri kümesi YAML dosyasının yolu |
| `epochs` | Eğitim için istenen adım sayısı |
| `batch` | Veri yükleyici için toplu iş boyutu |
| `name` | Eğitim sonucunun kaydedileceği klasör (`runs/detect`) |

## 📊 Model Evaluation

The trained models were evaluated using precision, recall, F1-score, mAP@50, mAP@50-95 and confusion matrix. Değerler `results/<model>/results.csv` dosyasının son satırından alınmıştır (Ultralytics eğitim çıktısı).

| Model | Epoch | Precision | Recall | mAP50 | mAP50-95 | Durum |
|---|---|---|---|---|---|---|
| YOLOv8n | — | — | — | — | — | ⚠️ Değerlendirme aşamasına ulaşmadı |
| YOLOv8s | 50/50 | 0.928 | 0.813 | 0.922 | 0.785 | ✅ Tamamlandı |
| YOLOv8l | 38/50 | 0.828 | 0.894 | 0.936 | 0.800 | ⚠️ 38. epoch'ta durduruldu |

### Evaluation Outputs

| Model | Confusion Matrix | Training Curves | P / R / F1 / PR Curves | Val Predictions |
|---|---|---|---|---|
| YOLOv8n | — | — | — | — |
| YOLOv8s | [confusion_matrix.png](results/yolov8s/confusion_matrix.png) | [results.png](results/yolov8s/results.png) | [P](results/yolov8s/P_curve.png) · [R](results/yolov8s/R_curve.png) · [F1](results/yolov8s/F1_curve.png) · [PR](results/yolov8s/PR_curve.png) | [val_batch0_pred.jpg](results/yolov8s/val_batch0_pred.jpg) |
| YOLOv8l | — | — | — | — |

![YOLOv8s karışıklık matrisi](results/yolov8s/confusion_matrix.png)

![YOLOv8s eğitim/değerlendirme grafikleri](results/yolov8s/results.png)

Karışıklık matrisi ve eğri grafikleri, en iyi sonucu veren **YOLOv8s** modelinin cacık, mercimek çorbası ve pilav gibi sık görülen sınıflarda yüksek doğrulukla tahmin yaptığını göstermektedir.

> **Not:** YOLOv8n koşusu değerlendirme/kaydetme aşamasına ulaşmadan durduğu için `confusion_matrix.png`, `results.csv` ve ağırlık dosyası mevcut değil (yalnızca `labels.jpg`, `labels_correlogram.jpg` ve `train_batch*.jpg` var). YOLOv8l koşusu 38. epoch'ta durduğu için `results.csv` ve ağırlıklar mevcut ama eğri/karışıklık matrisi görselleri üretilmemiş. Ayrıntı için `models/README.md` dosyasına bakınız.

---

## Kurulum

```bash
pip install -r requirements.txt
```

## Proje Yapısı

```
SmartMeal-YOLOv8/
│
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── price.py
│   ├── view_image.py
│   ├── view_one_image.py
│   └── XML_to_Yolo_txt.py
│
├── models/
│   ├── README.md             # Ağırlık dosyalarının durumu + Git LFS notu
│   ├── yolov8s/best.pt       # ~20 MB — repoda
│   └── yolov8l/best.pt       # ~227 MB — .gitignore ile hariç (bkz. models/README.md)
│
├── results/
│   ├── yolov8n/               # args.yaml, labels*.jpg, train_batch*.jpg (koşu yarım kaldı)
│   ├── yolov8s/               # confusion_matrix, P/R/F1/PR curve, results.png/csv, val_batch*
│   └── yolov8l/               # args.yaml, results.csv, labels*.jpg, train_batch*.jpg
│
├── docs/                      # Rapor görselleri (veri seti, parametreler vb.)
├── dataset/                   # (repoya dahil değil — bkz. Veri Seti bölümü)
├── fiyat.csv
├── yemek.yaml                 # Sınıf tanımları ve veri yolu (repoya eklenmeli)
├── requirements.txt
├── .gitignore
└── README.md
```

## Kullanım

1. **Etiketleri YOLO formatına çevir** (LabelImg ile oluşturulan XML dosyalarından):
   ```bash
   python src/XML_to_Yolo_txt.py
   ```
2. **Modeli eğit:**
   ```bash
   python src/train.py
   ```
3. **Doğrulama seti üzerinde toplu tahmin yap:**
   ```bash
   python src/predict.py
   ```
4. **Tek bir görsel üzerinde yemekleri algıla ve toplam fiyatı hesapla:**
   ```bash
   python src/price.py
   # veya, fiyat listesini görselin yanında göstermek için:
   python src/view_one_image.py
   ```

`src/` içindeki dosya yolları, projenin kök dizininden çalıştırıldığı varsayılarak göreli hale getirilmiştir (orijinal dosyalardaki makineye özgü mutlak Windows yolları kaldırılmıştır). `predict.py`, `price.py` ve `view_one_image.py` varsayılan olarak `models/yolov8s/best.pt` ağırlığını kullanır — repodaki tek tamamlanmış ve boyut olarak GitHub'a sığan model budur. YOLOv8l ile tahmin yapmak istersen bu yolu `models/yolov8l/best.pt` olarak değiştirmen yeterli (bkz. `models/README.md`).
