# 🚗 YOLOv8 Araç Tespit Sistemi

Modern ve kullanıcı dostu CLI arayüzü ile gelişmiş araç tespit sistemi.

## ✨ Özellikler

### 🎯 Ana Fonksiyonlar
- **🖼️ Tek Görüntü Analizi** - Bireysel görüntülerde araç tespiti
- **🎥 Video Analizi** - Video dosyalarında detaylı araç analizi
- **📹 Canlı Video Tespiti** - Gerçek zamanlı araç tespiti (webcam/video/IP kamera)
- **📊 Toplu Görüntü Analizi** - Klasör içindeki tüm görüntüleri toplu analiz
- **🔧 Model Eğitimi** - Özel veri seti ile model eğitimi
- **📈 Sonuç Görselleştirme** - Detaylı grafik ve istatistikler
- **ℹ️ Sistem Bilgileri** - GPU, CUDA ve sistem durumu

### 🎨 Kullanıcı Arayüzü
- **Rich CLI** - Renkli ve interaktif terminal arayüzü
- **Progress Bar** - İşlem durumu takibi
- **Tablo Görünümü** - Düzenli sonuç sunumu
- **Menü Sistemi** - Kolay navigasyon

## 🚀 Hızlı Başlangıç

### Kurulum
```bash
# Gerekli paketleri yükle
pip install -r requirements.txt
```

### Kullanım
```bash
# Model eğitimini yapmak
python train_yolov8.py 

# Ana uygulamayı başlat
python car_detector_cli.py
```

## 📋 Menü Seçenekleri

```
╔══════════════════════════════════════════════════════════════╗
║                    🚗 YOLOv8 Araç Tespit Sistemi            ║
║                     Birleşik CLI Uygulaması                  ║
╚══════════════════════════════════════════════════════════════╝

🎯 Ana Menü
┌────────────┬─────────────────────────────────────────────────┐
│ Seçenek    │ Açıklama                                        │
├────────────┼─────────────────────────────────────────────────┤
│ 1          │ 🖼️  Tek Görüntü Analizi                        │
│ 2          │ 🎥 Video Analizi                               │
│ 3          │ 📹 Canlı Video Tespiti                        │
│ 4          │ 📊 Toplu Görüntü Analizi                      │
│ 5          │ 🔧 Model Eğitimi                               │
│ 6          │ 📈 Sonuç Görselleştirme                       │
│ 7          │ ℹ️  Sistem Bilgileri                           │
│ 0          │ 🚪 Çıkış                                       │
└────────────┴─────────────────────────────────────────────────┘
```

## 🔧 Teknik Detaylar

### Model Bilgileri
- **Model:** YOLOv8n (Nano)
- **Framework:** Ultralytics
- **Sınıf:** Araç (Car)
- **Girdi Boyutu:** 640x640
- **GPU Desteği:** CUDA (RTX 5060 Laptop GPU)

### Performans Metrikleri
- **mAP50:** 0.612
- **mAP50-95:** 0.497
- **Precision:** 0.456
- **Recall:** 0.851
- **İşleme Hızı:** ~27 FPS (GPU)

### Veri Seti
- **Eğitim:** 86 görüntü
- **Doğrulama:** 86 görüntü
- **Toplam Etiket:** 1,089 araç

## 📁 Proje Yapısı

```
car-detection/
├── 📄 car_detector_cli.py          # Ana CLI uygulaması
├── 📖 README.md                   # Proje dokümantasyonu
├── 📋 requirements.txt            # Python bağımlılıkları
├── ⚙️ car_detection.yaml          # Veri seti konfigürasyonu
├── 🔧 train_yolov8.py             # Model eğitim scripti
├── 🚫 .gitignore                  # Git ignore kuralları
├── 📂 data/                       # Veri seti dizini
│   ├── 📂 train/                  # Eğitim veri seti
│   └── 📂 val/                    # Doğrulama veri seti
├── 📂 models/                     # Model dosyaları
│   └── 🎯 car_detection_best.pt   # Eğitilmiş model
├── 📂 outputs/                    # Tüm çıktı dosyaları
│   ├── 📂 traffic_video_analysis/
│   └── 📂 visualization_outputs/
└── 📂 runs/                       # Eğitim sonuçları ve loglar
```

## 💡 Kullanım Örnekleri

### 1. Tek Görüntü Analizi
```
🖼️ Tek Görüntü Analizi seçeneğini seçin
📁 Görüntü dosyası yolunu girin
🎚️ Güven eşiğini ayarlayın (0.0-1.0)
💾 Çıkış dosyası adını belirtin
```

### 2. Video Analizi
```
🎥 Video Analizi seçeneğini seçin
📁 Video dosyası yolunu girin
🎚️ Güven eşiğini ve frame atlama sayısını ayarlayın
📂 Çıkış klasörünü belirtin
```

### 3. Canlı Tespit
```
📹 Canlı Video Tespiti seçeneğini seçin
📹 Kaynak türünü seçin (webcam/video/ip)
🎚️ Parametreleri ayarlayın
⏱️ Maksimum süreyi belirtin (opsiyonel)
```
<img width="972" height="799" alt="Ekran görüntüsü 2025-09-30 153052" src="https://github.com/user-attachments/assets/e6421ce9-03fa-4915-ba3d-ea4a2af164ad" />

<img width="649" height="291" alt="Ekran görüntüsü 2025-09-30 153210" src="https://github.com/user-attachments/assets/4a7ec8ef-e829-4f8e-a19c-ed348d7b005b" />

<img width="791" height="586" alt="Ekran görüntüsü 2025-09-30 153107" src="https://github.com/user-attachments/assets/aa5cb8fb-7682-4fc8-a15e-0e38f73d3128" />

<img width="964" height="803" alt="Ekran görüntüsü 2025-09-30 153029" src="https://github.com/user-attachments/assets/98d183fa-58d5-4333-975a-7ff07b81cb9c" />

<img width="1118" height="685" alt="Ekran görüntüsü 2025-09-30 153304" src="https://github.com/user-attachments/assets/b6e18cd2-a203-499e-9532-38c69566ab10" />

<img width="792" height="472" alt="Ekran görüntüsü 2025-09-30 152100" src="https://github.com/user-attachments/assets/95b610e9-587c-4e6f-9903-cdf422af4dbd" />


## 🎨 Görselleştirme

### Eğitim Sonuçları
- **📈 Eğitim Metrikleri** - Loss, mAP, Precision, Recall grafikleri
- **🎯 Confusion Matrix** - Sınıf bazında performans matrisi
- **📊 Performans Özeti** - Detaylı metrik tablosu
- **🖼️ Örnek Tahminler** - Test görüntüleri üzerinde tahminler

### Video Analizi
- **📈 Zaman Serisi** - Zaman içinde araç sayısı değişimi
- **📊 Dağılım Grafikleri** - Araç sayısı ve güven skoru dağılımları
- **📋 İstatistik Tablosu** - Özet istatistikler

## ⚡ Performans Optimizasyonu

### GPU Hızlandırma
- **CUDA Desteği** - Otomatik GPU algılama
- **Batch İşleme** - Toplu analiz için optimize edilmiş
- **Bellek Yönetimi** - Verimli bellek kullanımı

### İşleme Hızı
- **Gerçek Zamanlı** - 27+ FPS canlı tespit
- **Video Analizi** - 6+ FPS video işleme
- **Toplu İşleme** - Paralel görüntü analizi

## 🔍 Sorun Giderme

### Yaygın Sorunlar
1. **Model Bulunamadı**
   - `models/car_detection_best.pt` dosyasının varlığını kontrol edin
   - Model eğitimini tamamlayın

2. **CUDA Hatası**
   - GPU sürücülerini güncelleyin
   - PyTorch CUDA sürümünü kontrol edin

3. **Video Açılamıyor**
   - Dosya yolunu ve formatını kontrol edin
   - Codec desteğini doğrulayın

### Sistem Gereksinimleri
- **Python:** 3.8+
- **RAM:** 8GB+ (önerilen)
- **GPU:** CUDA destekli (opsiyonel)
- **Disk:** 2GB+ boş alan

## 📞 Destek

Sorunlar için: ibrahimkutaysahin577@gmail.com
1. Sistem bilgilerini kontrol edin (Menü → 7)
2. Log dosyalarını inceleyin
3. GPU durumunu doğrulayın

## 🔄 Güncellemeler

### v2.0 - Birleşik CLI
- ✅ Tüm fonksiyonlar tek uygulamada
- ✅ Rich CLI arayüzü
- ✅ İnteraktif menü sistemi
- ✅ Gelişmiş görselleştirme
- ✅ Otomatik sonuç kaydetme

---

**🚗 YOLOv8 Araç Tespit Sistemi** - Modern, hızlı ve kullanıcı dostu araç tespit çözümü.
