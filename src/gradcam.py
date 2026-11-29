"""Анализ ошибок: примеры неверно распознанных тестовых картинок с картой Grad-CAM
(куда смотрела сеть) и подписью «факт / ответ / уверенность»."""
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from common import (model_name_from_run, find_samples, stratified_split, get_transforms, load_checkpoint, WeedDataset,
                    predict, CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD)


def target_layer(model, name):
    """Последний свёрточный блок перед классификатором."""
    return model.layer4 if name.startswith("resnet") else model.features


def grad_cam(model, layer, x):
    store = {}
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    h2 = layer.register_full_backward_hook(lambda m, gi, go: store.__setitem__("g", go[0]))
    model.zero_grad()
    out = model(x)
    prob = out.softmax(1)[0]
    pred = int(out.argmax(1))
    out[0, pred].backward()
    h1.remove(); h2.remove()
    w = store["g"].mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * store["a"]).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy(), pred, float(prob[pred])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--run_dir", required=True, help="папка запуска с best.pt, например results/mobilenet_v3_large_s2")
    ap.add_argument("--n", type=int, default=8, help="сколько ошибочных примеров показать")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = model_name_from_run(args.run_dir)
    model = load_checkpoint(name, os.path.join(args.run_dir, "best.pt"), device)
    for p in model.parameters():
        p.requires_grad = True
    layer = target_layer(model, name)
    samples, classes = find_samples(args.data_dir)
    _, _, test_s = stratified_split(samples, seed=0)
    tf = get_transforms(args.img_size, False)
    y, p = predict(model, DataLoader(WeedDataset(test_s, tf), batch_size=64, num_workers=args.workers), device)
    wrong = np.where(y != p)[0]
    print(f"ошибок на тесте: {len(wrong)} из {len(test_s)}")
    rng = np.random.RandomState(0)
    idx = rng.choice(wrong, size=min(args.n, len(wrong)), replace=False)
    names = classes if len(classes) == 9 else CLASS_NAMES
    mean = np.array(IMAGENET_MEAN)[:, None, None]
    std = np.array(IMAGENET_STD)[:, None, None]
    cols = 4
    rows = int(np.ceil(len(idx) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.5 * rows))
    axes = np.array(axes).reshape(-1)
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, idx):
        path, label = test_s[i]
        x = tf(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        cam, pred, conf = grad_cam(model, layer, x)
        img = np.clip((x[0].detach().cpu().numpy() * std + mean).transpose(1, 2, 0), 0, 1)
        ax.imshow(img)
        ax.imshow(cam, cmap="jet", alpha=0.4)
        ax.set_title(f"факт: {names[label]}\nответ: {names[pred]} ({conf:.2f})", fontsize=8, color="red")
    plt.tight_layout()
    out = os.path.join(args.run_dir, "errors_gradcam.png")
    plt.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
