# Лаб 6: чесна перевірка покращення на двох половинах COCO val2017.
# На половині A вибираю налаштування, на половині B тільки міряю приріст.
# Нового інференсу не треба, скрипт бере вже збережені predictions.json.

import argparse  # щоб передавати аргументи з терміналу
import contextlib  # щоб глушити зайвий друк pycocotools
import csv  # для запису результатів у таблицю
import io  # буфер, куди скидаю той зайвий друк
import random  # для перемішування id фото з фіксованим seed
from pathlib import Path  # зручна робота зі шляхами

from pycocotools.coco import COCO  # читає розмітку COCO
from pycocotools.cocoeval import COCOeval  # офіційний підрахунок AP

LAB = Path(__file__).resolve().parents[1]  # папка лаби, на рівень вище за scripts
ANN = LAB / "datasets" / "coco" / "annotations" / "instances_val2017.json"  # справжня розмітка val2017

RUNS = {  # назва прогону і де лежить його predictions.json
    "yolo_val_640": "runs/coco_val_n",  # yolo val, вхід 640
    "yolo_val_800": "runs/coco_val_n_800",  # yolo val, вхід 800
    "yolo_val_960": "runs/coco_val_n_960",  # yolo val, вхід 960
    "single_640": "runs/multiscale/single_640",  # база з мого скрипта
    "concat_640_960": "runs/multiscale/concat_640_960",  # просто склеєні рамки
    "nms_640_960": "runs/multiscale/nms_640_960",  # злиття через NMS
    "scale_aware_640_960": "runs/multiscale/scale_aware_640_960",  # моє злиття за розміром
    "flip_640": "runs/multiscale/flip_640",  # прохід з віддзеркаленням
    "single_640_s": "runs/multiscale/single_640_s",  # модель S, один прохід тим самим скриптом
}  # кінець списку прогонів


def quiet(fn, *args):  # запускає функцію і ховає її друк
    with contextlib.redirect_stdout(io.StringIO()):  # весь print іде в буфер
        return fn(*args)  # повертаю результат функції


def split(ids, seed):  # ділю фото на дві половини
    ids = sorted(ids)  # спочатку сортую, щоб порядок не залежав від файлу
    random.Random(seed).shuffle(ids)  # перемішую з фіксованим seed, щоб поділ повторювався
    half = len(ids) // 2  # 5000 фото, тобто по 2500
    return sorted(ids[:half]), sorted(ids[half:])  # половина A і половина B


def ap_on(gt, dt, img_ids):  # рахую AP тільки на заданих фото
    e = COCOeval(gt, dt, "bbox")  # оцінка рамок
    e.params.imgIds = img_ids  # обмежую потрібною половиною
    quiet(e.evaluate)  # зіставляю прогнози з розміткою
    quiet(e.accumulate)  # збираю криві точності
    quiet(e.summarize)  # рахую підсумкові метрики
    s = e.stats  # 12 чисел від pycocotools
    return {"AP": s[0], "AP_small": s[3], "AP_medium": s[4], "AP_large": s[5]}  # беру потрібні


def main():  # головна частина
    p = argparse.ArgumentParser()  # парсер аргументів
    p.add_argument("--seed", type=int, default=0)  # seed для поділу, у протоколі 0
    p.add_argument("--out", default=str(LAB / "runs" / "multiscale" / "halves.csv"))  # куди писати таблицю
    a = p.parse_args()  # читаю аргументи

    gt = quiet(COCO, str(ANN))  # завантажую розмітку
    A, B = split(gt.getImgIds(), a.seed)  # ділю на половини
    print(f"half A: {len(A)} images, half B: {len(B)} images")  # перевіряю що по 2500

    rows = []  # сюди збираю результати
    for name, path in RUNS.items():  # проходжу по всіх прогонах
        dt = quiet(gt.loadRes, str(LAB / path / "predictions.json"))  # читаю прогнози
        for half, ids in (("A", A), ("B", B)):  # окремо для кожної половини
            m = ap_on(gt, dt, ids)  # рахую метрики
            rows.append({"name": name, "half": half, **{k: round(v * 100, 2) for k, v in m.items()}})  # у відсотках
            print(rows[-1])  # показую в терміналі

    with open(a.out, "w", newline="") as f:  # записую все в csv
        w = csv.DictWriter(f, fieldnames=list(rows[0]))  # колонки беру з першого рядка
        w.writeheader()  # рядок з назвами колонок
        w.writerows(rows)  # самі результати
    print("saved", a.out)  # кажу куди зберегла


if __name__ == "__main__":  # якщо запускаю файл напряму
    main()  # то стартую
