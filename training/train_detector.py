import os
import torch
from ultralytics import YOLO

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

def main():

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        device = "cpu"

    model = YOLO("yolo11n.pt")

    results = model.train(
        data="dataset/yolo_dataset/data.yaml",

        epochs=1,
        imgsz=640,

        batch=100,
        device=device,

        workers=8,
        cache=True,

        amp=True,

        save=True,
        plots=True,

        patience=20,

        mosaic=1.0,
        mixup=0.2,
        fliplr=0.5,

        project="runs",
        name="mango_yolo11n"
    )

    print("Training selesai")

if __name__ == "__main__":
    main()