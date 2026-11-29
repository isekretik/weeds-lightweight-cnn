"""Прототип: распознать сорняк на одной картинке или на всех картинках папки.
Выводит класс, уверенность и время обработки одного кадра (мс).

Пример:
  python src/predict.py --run_dir results/mobilenet_v3_large_s2 --image photo.jpg
  python src/predict.py --run_dir results/mobilenet_v3_large_s2 --image папка_с_картинками/
"""
import argparse
import os
import time
import torch
from PIL import Image
from common import model_name_from_run, load_checkpoint, get_transforms, CLASS_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="папка запуска с best.pt")
    ap.add_argument("--image", required=True, help="файл .jpg/.png или папка с картинками")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--top", type=int, default=3, help="сколько лучших классов показать")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(model_name_from_run(args.run_dir), os.path.join(args.run_dir, "best.pt"), device)
    tf = get_transforms(args.img_size, False)
    if os.path.isdir(args.image):
        files = sorted(os.path.join(args.image, f) for f in os.listdir(args.image)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
    else:
        files = [args.image]
    with torch.no_grad():
        model(torch.zeros(1, 3, args.img_size, args.img_size, device=device))  # прогрев, чтобы время не включало инициализацию
        for path in files:
            t0 = time.perf_counter()
            x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            prob = model(x).softmax(1)[0]
            if device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            top = prob.topk(args.top)
            res = ", ".join(f"{CLASS_NAMES[int(i)]} {float(p):.2f}" for p, i in zip(top.values, top.indices))
            print(f"{os.path.basename(path)}: {res} | {ms:.0f} мс")


if __name__ == "__main__":
    main()
