#!/usr/bin/env bash
# Полный эксперимент: лёгкие модели x 3 seed, эталон ResNet-50 x 1 seed, замеры, устойчивость, ошибки, таблицы.
# Запускать из корня репозитория: bash scripts/run_all.sh /путь/к/DeepWeeds
# Список лёгких моделей можно изменить: LIGHT="mobilenet_v3_large efficientnet_b0" bash scripts/run_all.sh ...
set -e
DATA=${1:?укажите папку с данными}
EPOCHS=${EPOCHS:-15}
LIGHT=${LIGHT:-"mobilenet_v3_large efficientnet_b0"}
mkdir -p results
python src/class_distribution.py --data_dir "$DATA"
python src/benchmark.py
python src/train.py --data_dir "$DATA" --model resnet50 --seed 0 --epochs $EPOCHS
for M in $LIGHT; do
  for S in 0 1 2; do
    python src/train.py --data_dir "$DATA" --model $M --seed $S --epochs $EPOCHS
  done
  python src/robustness.py --data_dir "$DATA" --run_dir results/${M}_s0
  python src/gradcam.py --data_dir "$DATA" --run_dir results/${M}_s0
done
python src/aggregate.py
echo "Готово. Таблицы и рисунки в results/"
