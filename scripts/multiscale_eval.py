# Лаб 6: запуск YOLOv10 на кількох розмірах входу і злиття рамок.
# YOLOv10 працює без NMS, тому якщо просто склеїти результати з 640 і 960,
# виходять дублікати. Тут їх прибираю через NMS, а в режимі scale_aware
# дрібні об'єкти беру з 960, великі з 640.
# Приклад: python scripts/multiscale_eval.py --scales 640 960 --merge scale_aware --name test

import argparse  # читання параметрів з командного рядка
import csv  # запис таблиці результатів
import json  # збереження передбачень у форматі COCO
import time  # заміри часу
from pathlib import Path  # робота зі шляхами

import cv2  # читання картинок для віддзеркалення
import torch  # тензори з рамками
import torchvision  # тут є готовий NMS
from pycocotools.coco import COCO  # офіційна розмітка COCO
from pycocotools.cocoeval import COCOeval  # офіційний підрахунок AP

from ultralytics import YOLOv10  # модель з репозиторію авторів
from ultralytics.data.converter import coco80_to_coco91_class  # переклад номерів класів 80 -> 91

LAB = Path(__file__).resolve().parents[1]  # корінь проєкту (папка над scripts)
COCO_DIR = LAB / "datasets" / "coco"  # папка з COCO val2017
ANN = COCO_DIR / "annotations" / "instances_val2017.json"  # файл з правильними рамками
SMALL = 32 ** 2  # малий об'єкт за COCO: площа менше 32*32 пікселів
MEDIUM = 96 ** 2  # середній об'єкт: площа менше 96*96 пікселів


def run_scale(model, files, imgsz, device, flip=False):  # один прохід моделі по всіх картинках
    out = {}  # сюди складаю рамки для кожної картинки
    t0 = time.time()  # старт заміру часу
    for f in files:  # іду по всіх картинках
        img_id = int(f.stem)  # номер картинки в COCO = назва файлу
        if flip:  # прохід з віддзеркаленням
            im = cv2.imread(str(f))  # читаю картинку
            w = im.shape[1]  # ширина, потрібна щоб повернути рамки
            r = model.predict(im[:, ::-1].copy(), imgsz=imgsz, conf=0.001, max_det=300, device=device, verbose=False)[0]  # передбачення на віддзеркаленій картинці
            b = r.boxes.data.clone().cpu()  # рамки: x1, y1, x2, y2, впевненість, клас
            b[:, [0, 2]] = w - b[:, [2, 0]]  # повертаю рамки назад
        else:  # звичайний прохід
            r = model.predict(str(f), imgsz=imgsz, conf=0.001, max_det=300, device=device, verbose=False)[0]  # передбачення на картинці
            b = r.boxes.data.cpu()  # рамки: x1, y1, x2, y2, впевненість, клас
        out[img_id] = b  # зберігаю рамки цієї картинки
    dt = (time.time() - t0) / max(len(files), 1) * 1000  # середній час на картинку в мс
    print(f"  imgsz={imgsz}{' flip' if flip else ''}: {dt:.1f} ms/image")  # виводжу час
    return out, dt  # повертаю рамки і час


def merge(per_pass, mode, iou, small_from, large_from):  # зливаю рамки з кількох проходів
    merged = {}  # результат для кожної картинки
    for img_id in per_pass[0][1]:  # іду по всіх картинках
        parts = []  # рамки з усіх проходів для цієї картинки
        for (s, d) in per_pass:  # s - розмір входу, d - рамки цього проходу
            b = d[img_id]  # рамки цієї картинки з цього проходу
            if mode == "scale_aware" and len(b):  # режим з фільтром за розміром
                area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # площа кожної рамки
                if s == small_from:  # прохід на 960
                    b = b[area < MEDIUM]  # з 960 беру малі і середні
                elif s == large_from:  # прохід на 640
                    b = b[area >= SMALL]  # з 640 беру середні і великі
            parts.append(b)  # додаю до загального списку
        b = torch.cat(parts) if parts else torch.zeros((0, 6))  # склеюю всі рамки в одну таблицю
        if mode in ("nms", "scale_aware") and len(b):  # у цих режимах прибираю дублікати
            keep = torchvision.ops.batched_nms(b[:, :4], b[:, 4], b[:, 5].long(), iou)  # NMS окремо для кожного класу
            b = b[keep]  # лишаю тільки рамки після NMS
        b = b[b[:, 4].argsort(descending=True)][:300]  # сортую за впевненістю і лишаю 300 найкращих
        merged[img_id] = b  # зберігаю результат
    return merged  # повертаю злиті рамки


def to_coco_json(dets):  # перетворюю рамки у формат, який розуміє pycocotools
    cmap = coco80_to_coco91_class()  # таблиця переводу номерів класів
    res = []  # список усіх передбачень
    for img_id, b in dets.items():  # іду по картинках
        for x1, y1, x2, y2, c, k in b.tolist():  # іду по рамках
            res.append({  # одне передбачення
                "image_id": img_id,  # номер картинки
                "category_id": cmap[int(k)],  # клас у нумерації COCO
                "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],  # рамка як x, y, ширина, висота
                "score": round(c, 5),  # впевненість
            })  # кінець передбачення
    return res  # повертаю список


def main():  # головна функція
    p = argparse.ArgumentParser()  # парсер параметрів
    p.add_argument("--weights", default=str(LAB / "weights" / "yolov10n.pt"))  # файл ваг моделі
    p.add_argument("--scales", type=int, nargs="+", default=[640])  # розміри входу, наприклад 640 960
    p.add_argument("--flip", action="store_true")  # додати прохід з віддзеркаленням
    p.add_argument("--merge", choices=["concat", "nms", "scale_aware"], default="nms")  # спосіб злиття
    p.add_argument("--iou", type=float, default=0.6)  # поріг IoU для NMS
    p.add_argument("--limit", type=int, default=0)  # скільки картинок брати (0 = всі)
    p.add_argument("--device", default="mps")  # mps для Mac, cpu або cuda для інших
    p.add_argument("--name", required=True)  # назва запуску
    a = p.parse_args()  # читаю параметри

    files = sorted((COCO_DIR / "images" / "val2017").glob("*.jpg"))  # список картинок val2017
    if a.limit:  # якщо задано обмеження
        files = files[: a.limit]  # беру тільки перші картинки
    print(f"{len(files)} images, scales={a.scales}, flip={a.flip}, merge={a.merge}")  # що запускаю

    model = YOLOv10(a.weights)  # завантажую модель
    per_pass, times = [], []  # результати і час кожного проходу
    for s in a.scales:  # для кожного розміру входу
        d, dt = run_scale(model, files, s, a.device)  # прохід моделі
        per_pass.append((s, d))  # зберігаю рамки
        times.append(dt)  # зберігаю час
    if a.flip:  # якщо треба віддзеркалення
        d, dt = run_scale(model, files, a.scales[0], a.device, flip=True)  # прохід з віддзеркаленням
        per_pass.append((-a.scales[0], d))  # мінус = віддзеркалений прохід, фільтр за розміром до нього не застосовую
        times.append(dt)  # зберігаю час

    if len(per_pass) == 1:  # якщо прохід один, зливати нічого
        dets = {k: v[v[:, 4].argsort(descending=True)][:300] for k, v in per_pass[0][1].items()}  # тільки сортую і обрізаю до 300
    else:  # якщо проходів кілька
        dets = merge(per_pass, a.merge, a.iou, small_from=max(a.scales), large_from=min(a.scales))  # зливаю

    out_dir = LAB / "runs" / "multiscale" / a.name  # папка для результатів
    out_dir.mkdir(parents=True, exist_ok=True)  # створюю її
    pred_file = out_dir / "predictions.json"  # файл з передбаченнями
    pred_file.write_text(json.dumps(to_coco_json(dets)))  # зберігаю передбачення
    avg_boxes = sum(len(v) for v in dets.values()) / len(dets)  # скільки в середньому рамок на картинку

    gt = COCO(str(ANN))  # завантажую правильні рамки
    ev = COCOeval(gt, gt.loadRes(str(pred_file)), "bbox")  # готую підрахунок AP для рамок
    ev.params.imgIds = [int(f.stem) for f in files]  # рахую тільки по тих картинках, що запускала
    ev.evaluate()  # порівнюю передбачення з розміткою
    ev.accumulate()  # збираю статистику
    ev.summarize()  # друкую таблицю AP

    row = {  # рядок для таблиці результатів
        "name": a.name,  # назва запуску
        "images": len(files),  # скільки картинок
        "scales": " ".join(map(str, a.scales)),  # розміри входу
        "flip": a.flip,  # чи було віддзеркалення
        "merge": a.merge if len(per_pass) > 1 else "-",  # спосіб злиття
        "AP": round(ev.stats[0], 4),  # AP по IoU 0.5:0.95
        "AP50": round(ev.stats[1], 4),  # AP при IoU 0.5
        "AP75": round(ev.stats[2], 4),  # AP при IoU 0.75
        "AP_small": round(ev.stats[3], 4),  # AP для малих об'єктів
        "AP_medium": round(ev.stats[4], 4),  # AP для середніх
        "AP_large": round(ev.stats[5], 4),  # AP для великих
        "ms_per_image_total": round(sum(times), 1),  # сумарний час усіх проходів на картинку
        "avg_boxes_per_image": round(avg_boxes, 1),  # середня кількість рамок
    }  # кінець рядка
    csv_path = LAB / "runs" / "multiscale" / "results.csv"  # спільна таблиця для всіх запусків
    new = not csv_path.exists()  # чи це перший запуск
    with open(csv_path, "a", newline="") as fh:  # відкриваю таблицю на дописування
        w = csv.DictWriter(fh, fieldnames=list(row))  # записувач рядків
        if new:  # для першого запуску
            w.writeheader()  # пишу заголовок
        w.writerow(row)  # дописую рядок
    print("\nRESULT:", row)  # виводжу підсумок


if __name__ == "__main__":  # якщо файл запущено напряму
    main()  # запускаю головну функцію
