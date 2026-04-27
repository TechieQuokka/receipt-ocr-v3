"""
SROIE Benchmark - PaddleOCR 3.x
Usage:
  python ocr_sroie.py --split test
  python ocr_sroie.py --split test --max_images 10
  python ocr_sroie.py --single_image data/SROIE2019/test/img/X00016469670.jpg
"""

import os, re, json, time, argparse, unicodedata
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from PIL import Image

try:
    from paddleocr import PaddleOCR
    PADDLE_OK = True
except ImportError:
    PADDLE_OK = False
    print("[WARN] paddleocr not installed.")


# ── Config ────────────────────────────────────────────────────────────────────
@dataclass
class Config:
    lang: str = "en"
    use_gpu: bool = False
    data_root: str = "./data/SROIE2019"
    split: str = "test"
    max_images: int = -1
    output_dir: str = "./results"
    save_vis: bool = True
    rec_score_thresh: float = 0.5
    iou_thresh: float = 0.5


# ── OCR Engine ────────────────────────────────────────────────────────────────
class OCREngine:
    def __init__(self, cfg: Config):
        device = "gpu" if cfg.use_gpu else "cpu"
        print(f"[INFO] Initializing PaddleOCR (device={device}) ...")
        self.cfg = cfg
        self.ocr = PaddleOCR(
            lang=cfg.lang,
            device=device,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        print("[INFO] PaddleOCR ready.")

    def run(self, image_path: str) -> list[dict]:
        result = self.ocr.predict(image_path)
        if not result:
            return []
        res = result[0]
        lines = []
        for text, score, poly in zip(res["rec_texts"], res["rec_scores"], res["dt_polys"]):
            if score < self.cfg.rec_score_thresh:
                continue
            bbox = poly.tolist() if hasattr(poly, "tolist") else list(poly)
            lines.append({
                "bbox": bbox,
                "text": text.strip(),
                "confidence": round(float(score), 4),
            })
        return lines


# ── GT Loader ─────────────────────────────────────────────────────────────────
def load_gt(box_path: str) -> list[dict]:
    if not os.path.isfile(box_path):
        return []
    results = []
    with open(box_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split(",", 8)
            if len(parts) < 9:
                continue
            coords = list(map(float, parts[:8]))
            bbox = [[coords[0], coords[1]], [coords[2], coords[3]],
                    [coords[4], coords[5]], [coords[6], coords[7]]]
            results.append({"bbox": bbox, "text": parts[8].strip()})
    return results


# ── Metrics ───────────────────────────────────────────────────────────────────
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).upper()
    return re.sub(r"\s+", " ", text).strip()

def edit_distance(s1: str, s2: str) -> int:
    m, n = len(s1), len(s2)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            temp = dp[j]
            dp[j] = prev if s1[i-1] == s2[j-1] else 1 + min(prev, dp[j], dp[j-1])
            prev = temp
    return dp[n]

def cer(pred: str, gt: str) -> float:
    if not gt:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, gt) / len(gt)

def bbox_xywh(bbox):
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return min(xs), min(ys), max(xs), max(ys)

def bbox_iou(b1, b2) -> float:
    x1, y1, x2, y2 = bbox_xywh(b1)
    x3, y3, x4, y4 = bbox_xywh(b2)
    ix1, iy1 = max(x1, x3), max(y1, y3)
    ix2, iy2 = min(x2, x4), min(y2, y4)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (x2-x1)*(y2-y1) + (x4-x3)*(y4-y3) - inter
    return inter / union if union > 0 else 0.0

def match(preds, gts, thresh):
    matched_gt = set()
    tp = 0
    cer_scores = []
    for pred in preds:
        best_iou, best_idx = 0.0, -1
        for i, gt in enumerate(gts):
            if i in matched_gt:
                continue
            iou = bbox_iou(pred["bbox"], gt["bbox"])
            if iou > best_iou:
                best_iou, best_idx = iou, i
        if best_iou >= thresh and best_idx >= 0:
            tp += 1
            matched_gt.add(best_idx)
            p = normalize(pred["text"])
            g = normalize(gts[best_idx]["text"])
            cer_scores.append(cer(p, g))
    fp = len(preds) - tp
    fn = len(gts) - tp
    return tp, fp, fn, cer_scores


# ── Visualization ─────────────────────────────────────────────────────────────
def visualize(img_path, preds, gts, out_path):
    from PIL import ImageDraw
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    canvas = Image.new("RGB", (w*2+10, h), (240,240,240))
    canvas.paste(img, (0, 0))
    canvas.paste(img.copy(), (w+10, 0))
    draw = ImageDraw.Draw(canvas)
    for p in preds:
        pts = [(int(x), int(y)) for x, y in p["bbox"]]
        draw.line(pts + [pts[0]], fill=(0,200,0), width=2)
        draw.text(pts[0], p["text"][:20], fill=(0,150,0))
    for g in gts:
        pts = [(int(x)+w+10, int(y)) for x, y in g["bbox"]]
        draw.line(pts + [pts[0]], fill=(200,0,0), width=2)
    draw.rectangle([0,0,80,18], fill=(0,200,0))
    draw.text((4,2), "PRED", fill="white")
    draw.rectangle([w+10,0,w+90,18], fill=(200,0,0))
    draw.text((w+14,2), "GT", fill="white")
    canvas.save(out_path)


# ── Benchmark ─────────────────────────────────────────────────────────────────
def run_benchmark(cfg: Config):
    img_dir = Path(cfg.data_root) / cfg.split / "img"
    box_dir = Path(cfg.data_root) / cfg.split / "box"
    out_dir = Path(cfg.output_dir)
    vis_dir = out_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if cfg.max_images > 0:
        images = images[:cfg.max_images]

    print(f"\n{'='*60}")
    print(f"  SROIE Benchmark — PaddleOCR 3.x")
    print(f"  Split : {cfg.split}  |  Images: {len(images)}")
    print(f"{'='*60}\n")

    if not images:
        print(f"[ERROR] No images in {img_dir}")
        return

    engine = OCREngine(cfg)

    all_tp = all_fp = all_fn = 0
    all_cer = []
    all_ms = []
    per_image = []

    for idx, img_path in enumerate(images, 1):
        box_path = box_dir / (img_path.stem + ".txt")
        gts = load_gt(str(box_path))

        t0 = time.perf_counter()
        preds = engine.run(str(img_path))
        ms = (time.perf_counter() - t0) * 1000

        tp, fp, fn, cer_scores = match(preds, gts, cfg.iou_thresh)
        prec = tp/(tp+fp) if tp+fp > 0 else 0.0
        rec  = tp/(tp+fn) if tp+fn > 0 else 0.0
        f1   = 2*prec*rec/(prec+rec) if prec+rec > 0 else 0.0
        mean_cer = float(np.mean(cer_scores)) if cer_scores else 1.0

        all_tp += tp; all_fp += fp; all_fn += fn
        all_cer.append(mean_cer)
        all_ms.append(ms)

        print(f"[{idx:3d}/{len(images)}] {img_path.name}  "
              f"F1={f1:.3f}  CER={mean_cer:.3f}  "
              f"pred={len(preds)}  gt={len(gts)}  {ms:.0f}ms")

        per_image.append({
            "name": img_path.stem, "f1": round(f1,4),
            "cer": round(mean_cer,4), "precision": round(prec,4),
            "recall": round(rec,4), "num_pred": len(preds),
            "num_gt": len(gts), "ms": round(ms,1),
        })

        if cfg.save_vis:
            visualize(str(img_path), preds, gts, str(vis_dir / f"{img_path.stem}_vis.jpg"))

    # Summary
    micro_prec = all_tp/(all_tp+all_fp) if all_tp+all_fp > 0 else 0.0
    micro_rec  = all_tp/(all_tp+all_fn) if all_tp+all_fn > 0 else 0.0
    micro_f1   = 2*micro_prec*micro_rec/(micro_prec+micro_rec) if micro_prec+micro_rec > 0 else 0.0
    macro_f1   = float(np.mean([r["f1"] for r in per_image]))
    mean_cer   = float(np.mean(all_cer))
    avg_ms     = float(np.mean(all_ms))

    summary = {
        "model": "PaddleOCR-3.x (PP-OCRv5)",
        "dataset": f"SROIE2019/{cfg.split}",
        "num_images": len(per_image),
        "iou_thresh": cfg.iou_thresh,
        "detection": {
            "micro_precision": round(micro_prec,4),
            "micro_recall":    round(micro_rec,4),
            "micro_f1":        round(micro_f1,4),
            "macro_f1":        round(macro_f1,4),
        },
        "recognition": {"mean_cer": round(mean_cer,4)},
        "speed": {"avg_ms": round(avg_ms,1), "fps": round(1000/avg_ms,2)},
        "per_image": per_image,
    }

    result_path = out_dir / f"sroie_{cfg.split}_results.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"  RESULTS")
    print(f"{'='*60}")
    print(f"  Detection  Micro-F1  : {micro_f1:.4f}")
    print(f"             Macro-F1  : {macro_f1:.4f}")
    print(f"             Precision : {micro_prec:.4f}")
    print(f"             Recall    : {micro_rec:.4f}")
    print(f"  Recognition Mean CER : {mean_cer:.4f}")
    print(f"  Speed       Avg      : {avg_ms:.1f} ms/img  ({1000/avg_ms:.1f} fps)")
    print(f"{'='*60}")
    print(f"  Saved → {result_path}")
    if cfg.save_vis:
        print(f"  Vis   → {vis_dir}/")
    print()
    return summary


# ── Single image ──────────────────────────────────────────────────────────────
def run_single(image_path: str, cfg: Config):
    engine = OCREngine(cfg)
    t0 = time.perf_counter()
    preds = engine.run(image_path)
    ms = (time.perf_counter() - t0) * 1000
    print(f"\n{'─'*60}")
    print(f"{'#':>3}  {'CONF':>6}  TEXT")
    print(f"{'─'*60}")
    for i, p in enumerate(preds, 1):
        flag = "⚠" if p["confidence"] < 0.7 else " "
        print(f"{i:>3}  {p['confidence']:>6.4f}  {flag} {p['text']}")
    print(f"{'─'*60}")
    print(f"  {len(preds)} lines  |  {ms:.1f} ms\n")
    print("\n".join(p["text"] for p in preds))


# ── CLI ───────────────────────────────────────────────────────────────────────
def main():
    if not PADDLE_OK:
        print("[ERROR] pip install paddlepaddle paddleocr")
        return
    p = argparse.ArgumentParser()
    p.add_argument("--single_image", default="")
    p.add_argument("--split", default="test", choices=["train","test"])
    p.add_argument("--data_root", default="./data/SROIE2019")
    p.add_argument("--max_images", type=int, default=-1)
    p.add_argument("--output_dir", default="./results")
    p.add_argument("--lang", default="en")
    p.add_argument("--use_gpu", action="store_true")
    p.add_argument("--no_vis", action="store_true")
    p.add_argument("--rec_score_thresh", type=float, default=0.5)
    p.add_argument("--iou_thresh", type=float, default=0.5)
    args = p.parse_args()

    cfg = Config(
        lang=args.lang, use_gpu=args.use_gpu,
        split=args.split, data_root=args.data_root,
        max_images=args.max_images, output_dir=args.output_dir,
        save_vis=not args.no_vis,
        rec_score_thresh=args.rec_score_thresh,
        iou_thresh=args.iou_thresh,
    )
    if args.single_image:
        run_single(args.single_image, cfg)
    else:
        run_benchmark(cfg)

if __name__ == "__main__":
    main()
