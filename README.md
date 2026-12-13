# Лабораторна робота №6: YOLOv10

Стаття: **YOLOv10: Real-Time End-to-End Object Detection**, A. Wang et al., NeurIPS 2024, [arXiv:2405.14458](https://arxiv.org/abs/2405.14458).
Код авторів: [github.com/THU-MIG/yolov10](https://github.com/THU-MIG/yolov10), коміт `453c6e38a51e9d1d5a2aa5fb7f1014a711913397`.

## Файли

| Файл | Призначення |
|---|---|
| `scripts/multiscale_eval.py` | інференс YOLOv10 на кількох розмірах входу (і з віддзеркаленням), злиття результатів (concat / NMS / scale-aware) і оцінка AP на COCO val2017 через pycocotools |
| `configs/coco_val2017.yaml` | набір даних лише з COCO val2017 (5000 зображень) |
| `requirements.txt` | версії пакетів, з якими код працює на macOS (Apple Silicon, MPS), Python 3.9 |

## Встановлення

```bash
git clone https://github.com/THU-MIG/yolov10.git
git -C yolov10 checkout 453c6e38a51e9d1d5a2aa5fb7f1014a711913397
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e ./yolov10
yolo settings sync=False datasets_dir=$(pwd)/datasets
mkdir -p weights
curl -L -o weights/yolov10n.pt https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10n.pt
curl -L -o weights/yolov10s.pt https://github.com/THU-MIG/yolov10/releases/download/v1.1/yolov10s.pt
```

## Дані (COCO val2017)

```bash
mkdir -p datasets && cd datasets
curl -L -O https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017labels.zip
unzip -q coco2017labels.zip 'coco/labels/val2017/*' 'coco/annotations/instances_val2017.json' 'coco/val2017.txt'
cd ..
mkdir -p datasets/coco/images
curl -L -o datasets/coco/images/val2017.zip http://images.cocodataset.org/zips/val2017.zip
unzip -q datasets/coco/images/val2017.zip -d datasets/coco/images
```

## Запуск

Демо і відтворення AP зі статті кодом авторів:

```bash
yolo predict model=weights/yolov10n.pt source=yolov10/ultralytics/assets device=mps
yolo val model=weights/yolov10n.pt data=configs/coco_val2017.yaml device=mps batch=32 save_json=True
```

Експеримент з покращенням:

```bash
python -W ignore scripts/multiscale_eval.py --scales 640 --name single_640
python -W ignore scripts/multiscale_eval.py --scales 640 960 --merge concat --name concat_640_960
python -W ignore scripts/multiscale_eval.py --scales 640 960 --merge nms --name nms_640_960
python -W ignore scripts/multiscale_eval.py --scales 640 960 --merge scale_aware --name scale_aware_640_960
python -W ignore scripts/multiscale_eval.py --scales 640 --flip --merge nms --name flip_640
```

Результати кожного запуску дописуються в `runs/multiscale/results.csv`.

## Ліцензія

AGPL-3.0, як у коду авторів, бо скрипт використовує їхній пакет.
