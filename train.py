from ultralytics import YOLO
import torch


def main():
    print("Torch:", torch.__version__)
    print("CUDA:", torch.cuda.is_available())
    print("GPU Count:", torch.cuda.device_count())

    model = YOLO("weights/yolo26x.pt")

    model.train(
        data="data.yaml",
        epochs=100,
        imgsz=640,
        batch=16,
        workers=8,
        project="runs",
        name="thermal_ship_detection",
        pretrained=True
    )


if __name__ == "__main__":
    main()