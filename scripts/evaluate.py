"""Avaliação de qualidade unificada (mesmo código para todos os modelos, formatos e modos).

Métricas: mAP@0.5, mAP@0.5:0.95, precisão, recall e F1.
  - P/R/F1 "maxF1": no limiar de confiança que maximiza o F1 (convenção do Ultralytics).
  - P/R/F1 "@conf": num limiar fixo de operação (padrão 0.25), o que o drone usaria em campo.

Modos:
  full   a imagem inteira é redimensionada para imgsz (o padrão do YOLO)
  tiled  a imagem é fatiada em blocos imgsz×imgsz com sobreposição (SAHI) e as detecções
         são unidas. Essencial no HERIDAL (4000×3000, pessoas de ~50 px).

Uso:
  .venv/bin/python scripts/evaluate.py --weights runs/train/yolo26n_sard_640/weights/best.pt \
      --data configs/sard.yaml --mode full
  .venv/bin/python scripts/evaluate.py --weights ... --data configs/heridal.yaml --mode tiled
  # aceita .pt, .onnx ou pasta _ncnn_model (qualquer formato que o Ultralytics carregue)

Cada execução acrescenta uma linha em results/avaliacao.csv.
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

ROOT = Path(__file__).resolve().parents[1]
IOUV = np.linspace(0.5, 0.95, 10)  # limiares de IoU do mAP@0.5:0.95


def load_split(data_yaml: Path, split: str):
    cfg = yaml.safe_load(open(data_yaml))
    base = (data_yaml.parent / cfg["path"]).resolve()
    img_dir = base / cfg[split]
    lbl_dir = Path(str(img_dir).replace("/images/", "/labels/"))
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return imgs, lbl_dir


def read_gt(lbl_path: Path, W: int, H: int) -> np.ndarray:
    if not lbl_path.exists():
        return np.zeros((0, 4))
    rows = [list(map(float, l.split()[1:])) for l in open(lbl_path) if l.strip()]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows)
    x, y, w, h = a[:, 0] * W, a[:, 1] * H, a[:, 2] * W, a[:, 3] * H
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)


def match(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Matriz booleana (n_pred × 10): a predição é verdadeiro-positivo em cada limiar de IoU?
    Mesma lógica do DetectionValidator.match_predictions do Ultralytics."""
    tp = np.zeros((len(pred), len(IOUV)), dtype=bool)
    if len(pred) == 0 or len(gt) == 0:
        return tp
    iou = box_iou(torch.tensor(gt, dtype=torch.float32), torch.tensor(pred, dtype=torch.float32)).numpy()
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T  # pares (gt, pred)
        if m.shape[0]:
            m = np.concatenate([m, iou[m[:, 0], m[:, 1]][:, None]], 1)
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1].astype(int), i] = True
    return tp


class Predictor:
    def __init__(self, weights: str, imgsz: int, mode: str, overlap: float, device: str):
        self.imgsz, self.mode, self.overlap = imgsz, mode, overlap
        if mode == "full":
            self.model = YOLO(weights, task="detect")
            self.device = device
        else:
            from sahi import AutoDetectionModel
            self.model = AutoDetectionModel.from_pretrained(
                model_type="ultralytics", model_path=weights, confidence_threshold=0.01,
                device=device, image_size=imgsz)

    def __call__(self, path: Path):
        """Retorna (caixas xyxy em pixels da imagem original, confianças)."""
        if self.mode == "full":
            r = self.model.predict(str(path), imgsz=self.imgsz, conf=0.001, iou=0.7, max_det=300,
                                   classes=[0], device=self.device, verbose=False)[0]
            return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        from sahi.predict import get_sliced_prediction
        res = get_sliced_prediction(
            str(path), self.model, slice_height=self.imgsz, slice_width=self.imgsz,
            overlap_height_ratio=self.overlap, overlap_width_ratio=self.overlap,
            perform_standard_pred=False, postprocess_type="NMS", postprocess_match_threshold=0.5,
            verbose=0)
        ps = [p for p in res.object_prediction_list if p.category.id == 0]
        if not ps:
            return np.zeros((0, 4)), np.zeros(0)
        return (np.array([p.bbox.to_xyxy() for p in ps]), np.array([p.score.value for p in ps]))


def evaluate(a) -> dict:
    data = (ROOT / a.data) if not Path(a.data).is_absolute() else Path(a.data)
    imgs, lbl_dir = load_split(data, a.split)
    if a.limit:
        imgs = imgs[: a.limit]
    pred = Predictor(a.weights, a.imgsz, a.mode, a.overlap, a.device)

    tps, confs, n_gt, t_inf = [], [], 0, 0.0
    n_gt_img = []
    for p in imgs:
        with Image.open(p) as im:
            W, H = im.size
        gt = read_gt(lbl_dir / f"{p.stem}.txt", W, H)
        t0 = time.perf_counter()
        boxes, conf = pred(p)
        t_inf += time.perf_counter() - t0
        tps.append(match(boxes, gt))
        confs.append(conf)
        n_gt += len(gt)
        n_gt_img.append(len(gt))

    tp, conf = np.concatenate(tps), np.concatenate(confs)
    if a.save_preds:  # para o bootstrap (scripts/bootstrap.py): acertos e confianças por imagem
        Path(a.save_preds).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.save_preds, tp=tp, conf=conf,
                            img=np.concatenate([np.full(len(c), i) for i, c in enumerate(confs)]),
                            n_gt_img=np.array(n_gt_img), imgs=np.array([q.name for q in imgs]))
    pcls, tcls = np.zeros(len(conf)), np.zeros(n_gt)
    _, _, p, r, f1, ap, *_ = ap_per_class(tp, conf, pcls, tcls)

    # Ponto de operação fixo
    sel = conf >= a.conf
    tp_c = tp[sel, 0].sum()
    p_c = tp_c / max(sel.sum(), 1)
    r_c = tp_c / max(n_gt, 1)
    f1_c = 2 * p_c * r_c / max(p_c + r_c, 1e-16)

    return {
        "data_hora": datetime.now().isoformat(timespec="seconds"),
        "pesos": a.weights, "dataset": Path(a.data).stem, "split": a.split, "modo": a.mode,
        "imgsz": a.imgsz, "overlap": a.overlap if a.mode == "tiled" else "",
        "n_imgs": len(imgs), "n_pessoas": n_gt,
        "mAP50": round(float(ap[0, 0]), 4), "mAP50_95": round(float(ap[0].mean()), 4),
        "P_maxF1": round(float(p[0]), 4), "R_maxF1": round(float(r[0]), 4), "F1_maxF1": round(float(f1[0]), 4),
        "conf_op": a.conf, "P_conf": round(float(p_c), 4), "R_conf": round(float(r_c), 4), "F1_conf": round(float(f1_c), 4),
        "ms_por_img": round(1000 * t_inf / len(imgs), 1), "device": a.device, "obs": a.obs,
    }


if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--weights", required=True)
    ap_.add_argument("--data", required=True, help="configs/sard.yaml ou configs/heridal.yaml")
    ap_.add_argument("--split", default="test")
    ap_.add_argument("--mode", choices=["full", "tiled"], default="full")
    ap_.add_argument("--imgsz", type=int, default=640)
    ap_.add_argument("--overlap", type=float, default=0.2, help="sobreposição entre blocos (tiled)")
    ap_.add_argument("--conf", type=float, default=0.25, help="limiar do ponto de operação fixo")
    ap_.add_argument("--device", default="0", help="'0' = GPU, 'cpu' = CPU")
    ap_.add_argument("--limit", type=int, default=0, help="avaliar só N imagens (teste rápido)")
    ap_.add_argument("--out", default=str(ROOT / "results/avaliacao.csv"))
    ap_.add_argument("--save-preds", default="", help="salva acertos/confianças por imagem (.npz) para o bootstrap")
    ap_.add_argument("--obs", default="", help="anotação livre (ex.: 'INT8', 'poda 30%')")
    a = ap_.parse_args()

    row = evaluate(a)
    for k, v in row.items():
        print(f"{k:12s} {v}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
