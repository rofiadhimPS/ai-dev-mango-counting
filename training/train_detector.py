# scripts/train_yolov11_fast_view.py
import torch
from ultralytics import YOLO
import os

def main():
    print("=" * 50)
    if torch.cuda.is_available():
        device = 0
        print(f"✅ Menggunakan GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = "cpu"
        print("✅ Menggunakan CPU untuk fast-view.")
    print("=" * 50)

    # 1. Load model YOLOv11 Nano 
    model = YOLO("yolo11n.pt")  # Ultralytics hub model ID (auto-downloads)

    # 2. Jalankan training singkat TANPA menyimpan file ke harddisk
    print("Menjalankan training kilat...")
    metrics = model.train(
        data="/home/adhim/Documents/skripsi/draft-manggo counting/code development/ai-development/dataset/yolo_dataset/data.yaml",
        epochs=5,            # Cukup 5 epoch hanya untuk memicu proses membaca dataset
        imgsz=640,
        batch=10,
        device=device,
        workers=2,
        save=False,          # PENTING: Jangan simpan checkpoint .pt berkala
        project=None,        # PENTING: Jangan buat folder project runs/
        exist_ok=True,
        plots=False,          # PENTING: Jangan simpan grafik loss/PR-curve ke disk
        # val=False             # PENTING: Skip validasi untuk mempercepat proses (hanya untuk fast-view
    )

    print("\n" + "=" * 50)
    print("✅ TRAINING KILAT SELESAI (TIDAK ADA FILE YANG DISIMPAN)")
    print("=" * 50)
    
    # 3. Langsung tampilkan metrik evaluasi hasil training ke layar terminal
    print("\n📊 HASIL METRIK EVALUASI KELAS (MANGO):")
    print(f"- Mean Absolute Precision (mAP50): {metrics.results_dict['metrics/mAP50(B)']:.4f}")
    print(f"- mAP50-95: {metrics.results_dict['metrics/mAP50-95(B)']:.4f}")
    print(f"- Fitness Score: {metrics.fitness:.4f}")
    print("=" * 50)

if __name__ == "__main__":
    main()