"""Распределение классов в наборе DeepWeeds (таблица для главы про данные)."""
import argparse
import os
import pandas as pd
from common import find_samples, CLASS_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="results/class_distribution.csv")
    args = ap.parse_args()
    samples, classes = find_samples(args.data_dir)
    names = classes if len(classes) == 9 else CLASS_NAMES
    df = pd.DataFrame(samples, columns=["path", "label"])
    df["class"] = df["label"].map(lambda i: names[i])
    t = df["class"].value_counts().rename_axis("class").reset_index(name="n")
    t["share_%"] = (t["n"] / len(df) * 100).round(1)
    print(t.to_string(index=False))
    print("всего:", len(df))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    t.to_csv(args.out, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
