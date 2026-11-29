# Сравнение лёгких CNN для распознавания сорняков (DeepWeeds)

Код практической части курсового проекта. Сравниваются две лёгкие модели, MobileNetV3-Large и EfficientNet-B0, с переносом обучения с ImageNet.
ResNet-50 используется как эталон (референс, один запуск). Набор данных: DeepWeeds (17 509 изображений, 8 видов сорняков и класс «не сорняк»).

## Структура
| Файл | Что делает |
|---|---|
| `src/common.py` | данные, разбиение 60/20/20, модели, метрики |
| `src/train.py` | обучение одной модели с одним seed, ранняя остановка по macro-F1 |
| `src/class_distribution.py` | таблица распределения классов |
| `src/benchmark.py` | параметры, размер, GFLOPs, задержка на CPU/GPU |
| `src/robustness.py` | macro-F1 при размытии, шуме, смене яркости |
| `src/gradcam.py` | анализ ошибок: неверно распознанные картинки с картой Grad-CAM |
| `src/predict.py` | прототип: картинка → класс, уверенность и время обработки |
| `src/aggregate.py` | итоговые таблицы (среднее ± разброс по seed) и графики |
| `scripts/run_all.sh` | весь эксперимент одной командой |
| `scripts/make_synthetic.py` | игрушечные данные только для проверки кода |
| `notebooks/` | ноутбуки для запуска в Colab / Kaggle |

## Запуск (GPU)
1. Скачайте DeepWeeds (картинки с Zenodo, `labels.csv` из репозитория AlexOlsen/DeepWeeds) в одну папку.
2. `pip install -r requirements.txt`
3. Проверка на малой выборке: `python src/train.py --data_dir DATA --model mobilenet_v3_large --epochs 2 --max_train 500`
4. Одна модель: `python src/train.py --data_dir DATA --model resnet50 --seed 0 --epochs 15`
5. Всё сразу: `bash scripts/run_all.sh DATA` (лёгкие модели: `LIGHT="mobilenet_v3_large efficientnet_b0"`, эталон ResNet-50 обучается один раз с seed 0)
6. Прототип: `python src/predict.py --run_dir results/mobilenet_v3_large_s2 --image photo.jpg`

## Что важно для методики
- Разбиение train/val/test фиксировано (seed 0) и одинаково для всех моделей. Отличается только seed обучения.
- Лучшая эпоха выбирается по macro-F1 на val; тест используется один раз в конце.
- Скорость меряется отдельно от обучения: batch 1, 20 прогревочных и 100 замеров, берётся медиана.
- Результаты хранятся в `results/<модель>_s<seed>/` (`metrics.json`, `best.pt`), веса в репозиторий не добавляются.

## Результаты
Заполняется после завершения экспериментов (таблицы в `results/table_main.csv`).
