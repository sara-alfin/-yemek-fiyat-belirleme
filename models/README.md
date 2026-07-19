# Model Ağırlıkları

| Model | Dosya | Boyut | Repoda mı? |
|---|---|---|---|
| YOLOv8n | — | — | Eğitim tamamlanmadı, ağırlık dosyası yok |
| YOLOv8s | `yolov8s/best.pt` | ~20 MB | ✅ Evet — GitHub'ın 100 MB tekil dosya sınırının altında |
| YOLOv8l | `yolov8l/best.pt` | ~227 MB | ❌ Hayır — `.gitignore` ile hariç tutuldu |

## YOLOv8l ağırlığını nasıl paylaşırım?

`models/yolov8l/best.pt` (~227 MB), GitHub'ın normal `git push` ile kabul ettiği 100 MB tekil dosya sınırını aşıyor. Seçeneklerin:

1. **Git LFS** (repo içinde tutmak istersen):
   ```bash
   git lfs install
   git lfs track "models/yolov8l/*.pt"
   git add .gitattributes
   # .gitignore'daki "models/**/*.pt" satırını models/yolov8l için de
   # istisna yap: !models/yolov8l/best.pt
   git add models/yolov8l/best.pt
   git commit -m "YOLOv8l ağırlığını LFS ile ekle"
   git push
   ```
2. **GitHub Release** olarak ekle (repoyu şişirmeden dosyayı barındırır, LFS gerekmez).
3. Google Drive / Hugging Face Hub gibi harici bir depoya yükleyip README'den bağlantı ver.

## YOLOv8n neden yok?

Bu run'a ait zip'te sadece `args.yaml`, `labels.jpg`, `labels_correlogram.jpg` ve `train_batch*.jpg` dosyaları var; `results.csv`, `confusion_matrix.png` ve `weights/` klasörü boş — yani bu koşu değerlendirme/kaydetme aşamasına ulaşmadan durmuş. Eğer elinde tamamlanmış bir YOLOv8n koşusu varsa aynı yapıda (`results/yolov8n/`, `models/yolov8n/best.pt`) ekleyebilirsin.
