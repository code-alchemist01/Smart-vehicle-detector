#!/usr/bin/env python3
"""
YOLOv8n Car Detection Training Script
Bu script YOLOv8n modelini araba tespiti için eğitir.
"""

import os
from ultralytics import YOLO
import torch
from pathlib import Path

def check_gpu():
    """GPU durumunu kontrol et"""
    if torch.cuda.is_available():
        print(f"✅ GPU kullanılabilir: {torch.cuda.get_device_name(0)}")
        print(f"GPU Bellek: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return True
    else:
        print("⚠️ GPU bulunamadı, CPU kullanılacak")
        return False

def train_yolov8n():
    """YOLOv8n modelini eğit"""
    print("🚀 YOLOv8n EĞİTİMİ BAŞLIYOR...")
    print("=" * 50)
    
    # GPU kontrolü
    gpu_available = check_gpu()
    
    # Model yükle (YOLOv8n - en küçük ve hızlı model)
    model = YOLO('yolov8n.pt')  # Pretrained model indirilecek
    print("✅ YOLOv8n pretrained model yüklendi")
    
    # Eğitim parametreleri
    training_args = {
        'data': 'car_detection.yaml',  # Dataset config dosyası
        'epochs': 50,                  # Epoch sayısı (başlangıç için 50)
        'imgsz': 640,                 # Görüntü boyutu
        'batch': 16,                  # Batch size (GPU'ya göre ayarlanabilir)
        'name': 'car_detection_v1',   # Experiment adı
        'patience': 10,               # Early stopping patience
        'save': True,                 # Model kaydet
        'plots': True,                # Grafikleri kaydet
        'device': 0 if gpu_available else 'cpu',  # GPU/CPU seçimi
        'workers': 4,                 # Data loader worker sayısı
        'project': 'runs/detect',     # Sonuçların kaydedileceği klasör
        'exist_ok': True,             # Klasör varsa üzerine yaz
        'pretrained': True,           # Pretrained ağırlıkları kullan
        'optimizer': 'AdamW',         # Optimizer
        'lr0': 0.01,                  # Initial learning rate
        'lrf': 0.01,                  # Final learning rate
        'momentum': 0.937,            # Momentum
        'weight_decay': 0.0005,       # Weight decay
        'warmup_epochs': 3,           # Warmup epochs
        'warmup_momentum': 0.8,       # Warmup momentum
        'warmup_bias_lr': 0.1,        # Warmup bias learning rate
        'box': 7.5,                   # Box loss gain
        'cls': 0.5,                   # Class loss gain
        'dfl': 1.5,                   # DFL loss gain
        'pose': 12.0,                 # Pose loss gain
        'kobj': 1.0,                  # Keypoint obj loss gain
        'label_smoothing': 0.0,       # Label smoothing
        'nbs': 64,                    # Nominal batch size
        'hsv_h': 0.015,               # HSV-Hue augmentation
        'hsv_s': 0.7,                 # HSV-Saturation augmentation
        'hsv_v': 0.4,                 # HSV-Value augmentation
        'degrees': 0.0,               # Rotation degrees
        'translate': 0.1,             # Translation
        'scale': 0.5,                 # Scale
        'shear': 0.0,                 # Shear
        'perspective': 0.0,           # Perspective
        'flipud': 0.0,                # Flip up-down
        'fliplr': 0.5,                # Flip left-right
        'mosaic': 1.0,                # Mosaic augmentation
        'mixup': 0.0,                 # Mixup augmentation
        'copy_paste': 0.0,            # Copy-paste augmentation
    }
    
    print("📋 EĞİTİM PARAMETRELERİ:")
    for key, value in training_args.items():
        print(f"  {key}: {value}")
    
    print("\n🎯 EĞİTİM BAŞLIYOR...")
    
    try:
        # Modeli eğit
        results = model.train(**training_args)
        
        print("\n✅ EĞİTİM TAMAMLANDI!")
        print(f"En iyi model: models/car_detection_best.pt")
        print(f"Son model: runs/detect/car_detection_v1/weights/last.pt")
        
        return results
        
    except Exception as e:
        print(f"❌ Eğitim sırasında hata oluştu: {e}")
        return None

def validate_model():
    """Eğitilen modeli doğrula"""
    print("\n🔍 MODEL DOĞRULAMA...")
    
    best_model_path = "models/car_detection_best.pt"
    
    if os.path.exists(best_model_path):
        model = YOLO(best_model_path)
        
        # Validation set üzerinde test et
        results = model.val(data='car_detection.yaml')
        
        print("📊 DOĞRULAMA SONUÇLARI:")
        print(f"mAP50: {results.box.map50:.3f}")
        print(f"mAP50-95: {results.box.map:.3f}")
        print(f"Precision: {results.box.mp:.3f}")
        print(f"Recall: {results.box.mr:.3f}")
        
        return results
    else:
        print("❌ En iyi model bulunamadı!")
        return None

def test_inference():
    """Test görüntüsü üzerinde inference yap"""
    print("\n🖼️ TEST INFERENCE...")
    
    best_model_path = "models/car_detection_best.pt"
    
    if os.path.exists(best_model_path):
        model = YOLO(best_model_path)
        
        # Validation setinden bir görüntü seç
        test_image = "data/val/images/frame_0400.jpg"
        
        if os.path.exists(test_image):
            results = model(test_image, save=True, project="runs/detect", name="test_inference")
            print(f"✅ Test sonucu kaydedildi: runs/detect/test_inference/")
            
            # Sonuçları yazdır
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    print(f"Tespit edilen araba sayısı: {len(boxes)}")
                    for i, box in enumerate(boxes):
                        conf = box.conf[0].item()
                        print(f"  Araba {i+1}: Güven skoru {conf:.3f}")
                else:
                    print("Hiç araba tespit edilmedi")
        else:
            print(f"❌ Test görüntüsü bulunamadı: {test_image}")
    else:
        print("❌ En iyi model bulunamadı!")

def main():
    """Ana fonksiyon"""
    print("🚗 YOLOV8N ARABA TESPİTİ EĞİTİMİ")
    print("=" * 50)
    
    # Çalışma dizinini kontrol et
    if not os.path.exists('car_detection.yaml'):
        print("❌ car_detection.yaml dosyası bulunamadı!")
        return
    
    if not os.path.exists('data/train/images'):
        print("❌ data/train/images klasörü bulunamadı!")
        return
    
    if not os.path.exists('data/val/images'):
        print("❌ data/val/images klasörü bulunamadı!")
        return
    
    # Eğitimi başlat
    results = train_yolov8n()
    
    if results:
        # Modeli doğrula
        validate_model()
        
        # Test inference yap
        test_inference()
        
        print("\n🎉 TÜM İŞLEMLER TAMAMLANDI!")
        print("📁 Sonuçlar 'runs/detect/car_detection_v1/' klasöründe")
    else:
        print("❌ Eğitim başarısız oldu!")

if __name__ == "__main__":
    main()