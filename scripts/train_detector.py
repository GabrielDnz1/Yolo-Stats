"""Treina o detector (player, goalkeeper, referee, ball) num dataset YOLO de futebol.

Exemplo:
    python scripts/train_detector.py --data football/data.yaml --model yolo11m.pt --epochs 50
Precisa de `pip install -e .[ml]` e, de preferência, GPU (ou Google Colab).
"""
import argparse


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolo11m.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=1280)
    a = p.parse_args()
    from ultralytics import YOLO

    YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz)


if __name__ == "__main__":
    main()
