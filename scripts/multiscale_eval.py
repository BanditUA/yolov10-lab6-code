"""Multi-scale inference for YOLOv10 with a merging step, evaluated on COCO val2017.

Idea (Lab 6, improvement part):
  YOLOv10 is NMS-free: each object gets exactly one box from the one-to-one head.
  If we run the model several times (several input sizes / horizontal flip) and
  simply concatenate the outputs, every object appears several times -> duplicates
  -> AP drops. That is why the standard TTA trick breaks on YOLOv10.
  We add back one cheap merging step (class-wise NMS) only for the ensemble, and an
  optional scale-aware rule: small objects are taken from the high-resolution pass,
  large objects from the native 640 pass (at 960 px large objects get worse, see report).

Usage (from the Lab6 folder, venv active):
  python scripts/multiscale_eval.py --scales 640 --name single_640
  python scripts/multiscale_eval.py --scales 640 960 --merge concat --name concat_640_960
  python scripts/multiscale_eval.py --scales 640 960 --merge nms --name nms_640_960
  python scripts/multiscale_eval.py --scales 640 960 --merge scale_aware --name sa_640_960
Add --limit 500 for a quick run on the first 500 images.
"""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torchvision
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from ultralytics import YOLOv10
from ultralytics.data.converter import coco80_to_coco91_class

LAB = Path(__file__).resolve().parents[1]
COCO_DIR = LAB / "datasets" / "coco"
ANN = COCO_DIR / "annotations" / "instances_val2017.json"
SMALL = 32 ** 2  # COCO definition of a small object (area in px of the original image)


def run_scale(model, files, imgsz, device, flip=False):
    """Returns {image_id: tensor[N, 6]} with x1, y1, x2, y2, conf, cls in original pixels."""
    out = {}
    t0 = time.time()
    for f in files:
        img_id = int(f.stem)
        if flip:
            import cv2

            im = cv2.imread(str(f))
            w = im.shape[1]
            r = model.predict(im[:, ::-1].copy(), imgsz=imgsz, conf=0.001, max_det=300, device=device, verbose=False)[0]
            b = r.boxes.data.clone().cpu()
            b[:, [0, 2]] = w - b[:, [2, 0]]  # mirror boxes back
        else:
            r = model.predict(str(f), imgsz=imgsz, conf=0.001, max_det=300, device=device, verbose=False)[0]
            b = r.boxes.data.cpu()
        out[img_id] = b
    dt = (time.time() - t0) / max(len(files), 1) * 1000
    print(f"  imgsz={imgsz}{' flip' if flip else ''}: {dt:.1f} ms/image (whole predict call)")
    return out, dt


def merge(per_pass, scales, mode, iou, small_from, large_from):
    merged = {}
    for img_id in per_pass[0][1]:
        parts = []
        for (s, d) in per_pass:
            b = d[img_id]
            if mode == "scale_aware" and len(b):
                area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
                if s == small_from:
                    b = b[area < 96 ** 2]  # high-res pass: keep small + medium objects
                elif s == large_from:
                    b = b[area >= SMALL]  # native pass: keep medium + large objects
            parts.append(b)
        b = torch.cat(parts) if parts else torch.zeros((0, 6))
        if mode in ("nms", "scale_aware") and len(b):
            keep = torchvision.ops.batched_nms(b[:, :4], b[:, 4], b[:, 5].long(), iou)
            b = b[keep]
        b = b[b[:, 4].argsort(descending=True)][:300]
        merged[img_id] = b
    return merged


def to_coco_json(dets):
    cmap = coco80_to_coco91_class()
    res = []
    for img_id, b in dets.items():
        for x1, y1, x2, y2, c, k in b.tolist():
            res.append({"image_id": img_id, "category_id": cmap[int(k)],
                        "bbox": [round(x1, 3), round(y1, 3), round(x2 - x1, 3), round(y2 - y1, 3)],
                        "score": round(c, 5)})
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(LAB / "weights" / "yolov10n.pt"))
    p.add_argument("--scales", type=int, nargs="+", default=[640])
    p.add_argument("--flip", action="store_true", help="also run a horizontally flipped pass at the first scale")
    p.add_argument("--merge", choices=["concat", "nms", "scale_aware"], default="nms")
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="mps")
    p.add_argument("--name", required=True)
    a = p.parse_args()

    files = sorted((COCO_DIR / "images" / "val2017").glob("*.jpg"))
    if a.limit:
        files = files[: a.limit]
    print(f"{len(files)} images, scales={a.scales}, flip={a.flip}, merge={a.merge}")

    model = YOLOv10(a.weights)
    per_pass, times = [], []
    for s in a.scales:
        d, dt = run_scale(model, files, s, a.device)
        per_pass.append((s, d))
        times.append(dt)
    if a.flip:
        d, dt = run_scale(model, files, a.scales[0], a.device, flip=True)
        per_pass.append((-a.scales[0], d))  # negative = flipped pass, not filtered by size
        times.append(dt)

    if len(per_pass) == 1:
        dets = {k: v[v[:, 4].argsort(descending=True)][:300] for k, v in per_pass[0][1].items()}
    else:
        dets = merge(per_pass, a.scales, a.merge, a.iou, small_from=max(a.scales), large_from=min(a.scales))

    out_dir = LAB / "runs" / "multiscale" / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / "predictions.json"
    pred_file.write_text(json.dumps(to_coco_json(dets)))
    avg_boxes = sum(len(v) for v in dets.values()) / len(dets)

    gt = COCO(str(ANN))
    ev = COCOeval(gt, gt.loadRes(str(pred_file)), "bbox")
    ev.params.imgIds = [int(f.stem) for f in files]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()

    row = {"name": a.name, "images": len(files), "scales": " ".join(map(str, a.scales)), "flip": a.flip,
           "merge": a.merge if len(per_pass) > 1 else "-", "AP": round(ev.stats[0], 4), "AP50": round(ev.stats[1], 4),
           "AP75": round(ev.stats[2], 4), "AP_small": round(ev.stats[3], 4), "AP_medium": round(ev.stats[4], 4),
           "AP_large": round(ev.stats[5], 4), "ms_per_image_total": round(sum(times), 1),
           "avg_boxes_per_image": round(avg_boxes, 1)}
    csv_path = LAB / "runs" / "multiscale" / "results.csv"
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print("\nRESULT:", row)


if __name__ == "__main__":
    main()
