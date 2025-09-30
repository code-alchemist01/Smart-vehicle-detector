#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
🚗 YOLOv8 Araç Tespit Sistemi - Birleşik CLI Uygulaması
Tüm araç tespit fonksiyonlarını tek bir uygulamada toplayan gelişmiş CLI arayüzü
"""

import os
import sys
import cv2
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
import threading
import queue
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt, Confirm
from rich.layout import Layout
from rich.live import Live
import click

# Rich console setup
console = Console()

class CarDetectorCLI:
    """Birleşik Araç Tespit CLI Uygulaması"""
    
    def __init__(self):
        self.model = None
        self.model_path = "models/car_detection_best.pt"
        self.console = Console()
        
    def load_model(self):
        """Model yükleme"""
        if self.model is None:
            try:
                with self.console.status("[bold green]Model yükleniyor..."):
                    self.model = YOLO(self.model_path)
                self.console.print("✅ [bold green]Model başarıyla yüklendi!")
                return True
            except Exception as e:
                self.console.print(f"❌ [bold red]Model yüklenemedi: {e}")
                return False
        return True
    
    def show_banner(self):
        """Uygulama banner'ı"""
        banner = """
╔══════════════════════════════════════════════════════════════╗
║                    🚗 YOLOv8 Araç Tespit Sistemi            ║
║                     Birleşik CLI Uygulaması                  ║
╚══════════════════════════════════════════════════════════════╝
        """
        self.console.print(Panel(banner, style="bold blue"))
    
    def show_main_menu(self):
        """Ana menü"""
        table = Table(title="🎯 Ana Menü", style="cyan")
        table.add_column("Seçenek", style="bold yellow", width=12)
        table.add_column("Açıklama", style="white")
        
        table.add_row("1", "🖼️  Tek Görüntü Analizi")
        table.add_row("2", "🎥 Video Analizi")
        table.add_row("3", "📹 Canlı Video Tespiti")
        table.add_row("4", "📊 Toplu Görüntü Analizi")
        table.add_row("5", "🔧 Model Eğitimi")
        table.add_row("6", "📈 Sonuç Görselleştirme")
        table.add_row("7", "ℹ️  Sistem Bilgileri")
        table.add_row("0", "🚪 Çıkış")
        
        self.console.print(table)
    
    def analyze_single_image(self):
        """Tek görüntü analizi"""
        self.console.print("\n[bold cyan]🖼️ Tek Görüntü Analizi[/bold cyan]")
        
        if not self.load_model():
            return
        
        # Görüntü yolu al
        image_path = Prompt.ask("📁 Görüntü dosyası yolu")
        
        if not os.path.exists(image_path):
            self.console.print("❌ [bold red]Dosya bulunamadı!")
            return
        
        # Güven eşiği
        confidence = float(Prompt.ask("🎚️ Güven eşiği (0.0-1.0)", default="0.5"))
        
        # Çıkış dosyası
        output_path = Prompt.ask("💾 Çıkış dosyası (boş bırakın: otomatik)", default="")
        if not output_path:
            output_path = f"detection_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        
        try:
            with self.console.status("[bold green]Analiz ediliyor..."):
                # Tespit
                results = self.model(image_path, conf=confidence)
                
                # Sonuçları işle
                annotated_img = results[0].plot()
                cv2.imwrite(output_path, annotated_img)
                
                # İstatistikler
                car_count = 0
                confidences = []
                
                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        if int(box.cls[0]) == 0:  # Araç sınıfı
                            car_count += 1
                            confidences.append(float(box.conf[0]))
                
                # Sonuçları göster
                result_table = Table(title="📊 Analiz Sonuçları")
                result_table.add_column("Metrik", style="cyan")
                result_table.add_column("Değer", style="yellow")
                
                result_table.add_row("🚗 Tespit Edilen Araç", str(car_count))
                if confidences:
                    result_table.add_row("📈 Ortalama Güven", f"{np.mean(confidences):.3f}")
                    result_table.add_row("📊 Maksimum Güven", f"{np.max(confidences):.3f}")
                    result_table.add_row("📉 Minimum Güven", f"{np.min(confidences):.3f}")
                result_table.add_row("💾 Çıkış Dosyası", output_path)
                
                self.console.print(result_table)
                
        except Exception as e:
            self.console.print(f"❌ [bold red]Hata: {e}")
    
    def analyze_video(self):
        """Video analizi"""
        self.console.print("\n[bold cyan]🎥 Video Analizi[/bold cyan]")
        
        if not self.load_model():
            return
        
        # Video yolu
        video_path = Prompt.ask("📁 Video dosyası yolu")
        
        if not os.path.exists(video_path):
            self.console.print("❌ [bold red]Dosya bulunamadı!")
            return
        
        # Parametreler
        confidence = float(Prompt.ask("🎚️ Güven eşiği", default="0.5"))
        skip_frames = int(Prompt.ask("⏭️ Atlanan frame sayısı", default="5"))
        output_dir = Prompt.ask("📂 Çıkış klasörü", default="video_analysis_results")
        
        # Çıkış klasörü oluştur
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # Video aç
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            # İstatistikler
            frame_data = []
            frame_count = 0
            processed_frames = 0
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeElapsedColumn(),
                console=self.console
            ) as progress:
                
                task = progress.add_task("Video analiz ediliyor...", total=total_frames//skip_frames)
                
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    frame_count += 1
                    
                    # Frame atla
                    if frame_count % skip_frames != 0:
                        continue
                    
                    processed_frames += 1
                    
                    # Tespit
                    results = self.model(frame, conf=confidence, verbose=False)
                    
                    # Sonuçları kaydet
                    car_count = 0
                    confidences = []
                    
                    if results[0].boxes is not None:
                        for box in results[0].boxes:
                            if int(box.cls[0]) == 0:
                                car_count += 1
                                confidences.append(float(box.conf[0]))
                    
                    frame_data.append({
                        'frame': frame_count,
                        'timestamp': frame_count / fps,
                        'car_count': car_count,
                        'avg_confidence': np.mean(confidences) if confidences else 0,
                        'max_confidence': np.max(confidences) if confidences else 0
                    })
                    
                    progress.update(task, advance=1)
            
            cap.release()
            
            # Sonuçları kaydet
            df = pd.DataFrame(frame_data)
            df.to_csv(f"{output_dir}/analysis_results.csv", index=False)
            
            # İstatistikler
            total_detections = df['car_count'].sum()
            avg_cars_per_frame = df['car_count'].mean()
            max_cars = df['car_count'].max()
            
            # Özet rapor
            summary = {
                'video_info': {
                    'total_frames': total_frames,
                    'processed_frames': processed_frames,
                    'fps': fps,
                    'duration': total_frames / fps
                },
                'detection_stats': {
                    'total_detections': int(total_detections),
                    'avg_cars_per_frame': float(avg_cars_per_frame),
                    'max_cars_in_frame': int(max_cars),
                    'frames_with_cars': int((df['car_count'] > 0).sum())
                }
            }
            
            with open(f"{output_dir}/summary.json", 'w') as f:
                json.dump(summary, f, indent=2)
            
            # Görselleştirme
            self._create_video_charts(df, output_dir)
            
            # Sonuçları göster
            self._show_video_results(summary, output_dir)
            
        except Exception as e:
            self.console.print(f"❌ [bold red]Hata: {e}")
    
    def live_detection(self):
        """Canlı tespit"""
        self.console.print("\n[bold cyan]📹 Canlı Video Tespiti[/bold cyan]")
        
        if not self.load_model():
            return
        
        # Kaynak seçimi
        source_type = Prompt.ask(
            "📹 Video kaynağı", 
            choices=["webcam", "video", "ip"], 
            default="webcam"
        )
        
        if source_type == "webcam":
            source = 0
        elif source_type == "video":
            source = Prompt.ask("📁 Video dosyası yolu")
        else:  # ip
            source = Prompt.ask("🌐 IP kamera URL'si")
        
        confidence = float(Prompt.ask("🎚️ Güven eşiği", default="0.5"))
        max_duration = Prompt.ask("⏱️ Maksimum süre (saniye, boş=sınırsız)", default="")
        
        if max_duration:
            max_duration = float(max_duration)
        else:
            max_duration = None
        
        try:
            self._run_live_detection(source, confidence, max_duration)
        except Exception as e:
            self.console.print(f"❌ [bold red]Hata: {e}")
    
    def batch_analysis(self):
        """Toplu analiz"""
        self.console.print("\n[bold cyan]📊 Toplu Görüntü Analizi[/bold cyan]")
        
        if not self.load_model():
            return
        
        # Klasör yolu
        input_dir = Prompt.ask("📂 Görüntü klasörü yolu")
        
        if not os.path.exists(input_dir):
            self.console.print("❌ [bold red]Klasör bulunamadı!")
            return
        
        # Parametreler
        confidence = float(Prompt.ask("🎚️ Güven eşiği", default="0.5"))
        output_dir = Prompt.ask("📂 Çıkış klasörü", default="batch_analysis_results")
        
        # Görüntü dosyalarını bul
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        
        for ext in image_extensions:
            image_files.extend(Path(input_dir).glob(f"*{ext}"))
            image_files.extend(Path(input_dir).glob(f"*{ext.upper()}"))
        
        if not image_files:
            self.console.print("❌ [bold red]Görüntü dosyası bulunamadı!")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Toplu analiz
        results = []
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=self.console
        ) as progress:
            
            task = progress.add_task("Görüntüler analiz ediliyor...", total=len(image_files))
            
            for img_path in image_files:
                try:
                    # Tespit
                    detection_results = self.model(str(img_path), conf=confidence)
                    
                    # Sonuçları işle
                    car_count = 0
                    confidences = []
                    
                    if detection_results[0].boxes is not None:
                        for box in detection_results[0].boxes:
                            if int(box.cls[0]) == 0:
                                car_count += 1
                                confidences.append(float(box.conf[0]))
                    
                    results.append({
                        'filename': img_path.name,
                        'car_count': car_count,
                        'avg_confidence': np.mean(confidences) if confidences else 0,
                        'max_confidence': np.max(confidences) if confidences else 0
                    })
                    
                    # Annotated görüntüyü kaydet
                    annotated = detection_results[0].plot()
                    output_path = os.path.join(output_dir, f"detected_{img_path.name}")
                    cv2.imwrite(output_path, annotated)
                    
                except Exception as e:
                    self.console.print(f"⚠️ [yellow]{img_path.name} işlenirken hata: {e}")
                
                progress.update(task, advance=1)
        
        # Sonuçları kaydet
        df = pd.DataFrame(results)
        df.to_csv(f"{output_dir}/batch_results.csv", index=False)
        
        # İstatistikler
        total_images = len(results)
        total_cars = df['car_count'].sum()
        avg_cars = df['car_count'].mean()
        images_with_cars = (df['car_count'] > 0).sum()
        
        # Sonuçları göster
        stats_table = Table(title="📊 Toplu Analiz Sonuçları")
        stats_table.add_column("Metrik", style="cyan")
        stats_table.add_column("Değer", style="yellow")
        
        stats_table.add_row("📁 Toplam Görüntü", str(total_images))
        stats_table.add_row("🚗 Toplam Araç Tespiti", str(int(total_cars)))
        stats_table.add_row("📈 Ortalama Araç/Görüntü", f"{avg_cars:.2f}")
        stats_table.add_row("✅ Araç Bulunan Görüntü", str(int(images_with_cars)))
        stats_table.add_row("📂 Sonuçlar Klasörü", output_dir)
        
        self.console.print(stats_table)
    
    def train_model(self):
        """Model eğitimi"""
        self.console.print("\n[bold cyan]🔧 Model Eğitimi[/bold cyan]")
        
        # Eğitim parametreleri
        epochs = int(Prompt.ask("🔄 Epoch sayısı", default="50"))
        batch_size = int(Prompt.ask("📦 Batch boyutu", default="16"))
        img_size = int(Prompt.ask("🖼️ Görüntü boyutu", default="640"))
        
        config_path = "car_detection.yaml"
        if not os.path.exists(config_path):
            self.console.print("❌ [bold red]Konfigürasyon dosyası bulunamadı!")
            return
        
        try:
            with self.console.status("[bold green]Model eğitiliyor..."):
                model = YOLO('yolov8n.pt')
                results = model.train(
                    data=config_path,
                    epochs=epochs,
                    batch=batch_size,
                    imgsz=img_size,
                    project='runs/detect',
                    name='car_detection_v1',
                    exist_ok=True
                )
            
            self.console.print("✅ [bold green]Model eğitimi tamamlandı!")
            self.console.print(f"📁 Model dosyası: models/car_detection_best.pt")
            
        except Exception as e:
            self.console.print(f"❌ [bold red]Eğitim hatası: {e}")
    
    def visualize_results(self):
        """Sonuç görselleştirme"""
        self.console.print("\n[bold cyan]📈 Sonuç Görselleştirme[/bold cyan]")
        
        viz_type = Prompt.ask(
            "📊 Görselleştirme türü",
            choices=["training", "video", "batch"],
            default="training"
        )
        
        if viz_type == "training":
            self._visualize_training_results()
        elif viz_type == "video":
            self._visualize_video_results()
        else:
            self._visualize_batch_results()
    
    def show_system_info(self):
        """Sistem bilgileri"""
        self.console.print("\n[bold cyan]ℹ️ Sistem Bilgileri[/bold cyan]")
        
        import torch
        import platform
        
        info_table = Table(title="🖥️ Sistem Bilgileri")
        info_table.add_column("Bileşen", style="cyan")
        info_table.add_column("Bilgi", style="yellow")
        
        info_table.add_row("🐍 Python Sürümü", platform.python_version())
        info_table.add_row("💻 İşletim Sistemi", platform.system())
        info_table.add_row("🔥 PyTorch Sürümü", torch.__version__)
        info_table.add_row("🚀 CUDA Mevcut", "✅ Evet" if torch.cuda.is_available() else "❌ Hayır")
        
        if torch.cuda.is_available():
            info_table.add_row("🎮 GPU Adı", torch.cuda.get_device_name(0))
            info_table.add_row("💾 GPU Belleği", f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        info_table.add_row("🤖 Model Yolu", self.model_path)
        info_table.add_row("📁 Model Mevcut", "✅ Evet" if os.path.exists(self.model_path) else "❌ Hayır")
        
        self.console.print(info_table)
    
    def _run_live_detection(self, source, confidence, max_duration):
        """Canlı tespit çalıştır"""
        # Video açma
        if isinstance(source, int) or source.isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            raise ValueError(f"Video kaynağı açılamadı: {source}")
        
        # Video bilgileri
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        self.console.print(f"📊 Video: {width}x{height}, {fps:.2f} FPS")
        self.console.print("🔴 Canlı tespit başlıyor... (Çıkmak için 'q' tuşuna basın)")
        
        frame_count = 0
        start_time = time.time()
        max_frames = int(max_duration * fps) if max_duration else None
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                if max_frames and frame_count > max_frames:
                    break
                
                # Tespit
                results = self.model(frame, conf=confidence, verbose=False)
                annotated_frame = results[0].plot()
                
                # Araç sayısı
                car_count = 0
                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        if int(box.cls[0]) == 0:
                            car_count += 1
                
                # Bilgi paneli
                cv2.putText(annotated_frame, f"Frame: {frame_count}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(annotated_frame, f"Cars: {car_count}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Göster
                cv2.imshow('Canli Arac Tespiti', annotated_frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            
            self.console.print(f"\n📊 Toplam frame: {frame_count}")
            self.console.print(f"⏱️ Süre: {total_time:.2f} saniye")
            self.console.print(f"🚀 Ortalama FPS: {avg_fps:.2f}")
    
    def _create_video_charts(self, df, output_dir):
        """Video analizi grafikleri"""
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Zaman içinde araç sayısı
        axes[0, 0].plot(df['timestamp'], df['car_count'], linewidth=2)
        axes[0, 0].set_title('Zaman İçinde Araç Sayısı')
        axes[0, 0].set_xlabel('Zaman (saniye)')
        axes[0, 0].set_ylabel('Araç Sayısı')
        
        # Araç sayısı dağılımı
        axes[0, 1].hist(df['car_count'], bins=20, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Araç Sayısı Dağılımı')
        axes[0, 1].set_xlabel('Araç Sayısı')
        axes[0, 1].set_ylabel('Frekans')
        
        # Güven skoru dağılımı
        confidence_data = df[df['avg_confidence'] > 0]['avg_confidence']
        if len(confidence_data) > 0:
            axes[1, 0].hist(confidence_data, bins=20, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Güven Skoru Dağılımı')
        axes[1, 0].set_xlabel('Ortalama Güven Skoru')
        axes[1, 0].set_ylabel('Frekans')
        
        # Özet istatistikler
        stats_text = f"""
        Toplam Frame: {len(df)}
        Toplam Tespit: {df['car_count'].sum()}
        Ortalama Araç/Frame: {df['car_count'].mean():.2f}
        Maksimum Araç: {df['car_count'].max()}
        """
        axes[1, 1].text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center')
        axes[1, 1].set_title('Özet İstatistikler')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/analysis_charts.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _show_video_results(self, summary, output_dir):
        """Video analizi sonuçlarını göster"""
        result_table = Table(title="📊 Video Analizi Sonuçları")
        result_table.add_column("Metrik", style="cyan")
        result_table.add_column("Değer", style="yellow")
        
        video_info = summary['video_info']
        detection_stats = summary['detection_stats']
        
        result_table.add_row("🎬 Toplam Frame", str(video_info['total_frames']))
        result_table.add_row("🔍 İşlenen Frame", str(video_info['processed_frames']))
        result_table.add_row("⏱️ Video Süresi", f"{video_info['duration']:.2f} saniye")
        result_table.add_row("🚗 Toplam Tespit", str(detection_stats['total_detections']))
        result_table.add_row("📈 Ort. Araç/Frame", f"{detection_stats['avg_cars_per_frame']:.2f}")
        result_table.add_row("📊 Maks. Araç", str(detection_stats['max_cars_in_frame']))
        result_table.add_row("📂 Sonuçlar", output_dir)
        
        self.console.print(result_table)
    
    def run(self):
        """Ana uygulama döngüsü"""
        self.show_banner()
        
        while True:
            try:
                self.show_main_menu()
                choice = Prompt.ask("\n🎯 Seçiminizi yapın", choices=["0", "1", "2", "3", "4", "5", "6", "7"])
                
                if choice == "0":
                    self.console.print("\n👋 [bold green]Güle güle!")
                    break
                elif choice == "1":
                    self.analyze_single_image()
                elif choice == "2":
                    self.analyze_video()
                elif choice == "3":
                    self.live_detection()
                elif choice == "4":
                    self.batch_analysis()
                elif choice == "5":
                    self.train_model()
                elif choice == "6":
                    self.visualize_results()
                elif choice == "7":
                    self.show_system_info()
                
                if choice != "0":
                    input("\n⏸️ Devam etmek için Enter tuşuna basın...")
                    self.console.clear()
                
            except KeyboardInterrupt:
                self.console.print("\n\n👋 [bold yellow]Çıkış yapılıyor...")
                break
            except Exception as e:
                self.console.print(f"\n❌ [bold red]Beklenmeyen hata: {e}")
                input("⏸️ Devam etmek için Enter tuşuna basın...")

def main():
    """Ana fonksiyon"""
    try:
        app = CarDetectorCLI()
        app.run()
    except Exception as e:
        console.print(f"❌ [bold red]Uygulama hatası: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())