"""Gera as variantes otimizadas de um modelo treinado (Fase 3): resolução × precisão.

Para cada imgsz:
  FP32  exportação ONNX direta do Ultralytics
  INT8  quantização estática (pesos E ativações em 8 bits) com onnxruntime:
        - calibração: N imagens de TREINO do SARD (nunca val/test), mesmo letterbox do benchmark
        - formato QDQ, pesos int8 por canal, ativações uint8, método de calibração configurável
        - a DECODIFICAÇÃO da cabeça (Reshape/Concat/Sigmoid/... após as últimas Conv) fica em FP32:
          a saída junta coordenadas (0–imgsz) e scores (0–1) num tensor só; com uma escala única
          de 8 bits os scores viram zero (mAP = 0 sem esta exclusão — ver docs/decisoes.md D8).
          Todas as convoluções, inclusive as da cabeça, continuam INT8.
  NCNN  pasta *_ncnn_model (FP32/FP16), para o Orange Pi

Saída: models/<nome>_<imgsz>_<fp32|int8>.onnx e models/<nome>_<imgsz>_ncnn_model/

Uso:
  .venv/bin/python scripts/make_variants.py --weights runs/train/yolo26n_sard_640/weights/best.pt \
      --name yolo26n --imgsz 640 416 320
"""
import argparse
import shutil
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from ultralytics import YOLO

import sys
sys.path.insert(0, str(Path(__file__).parent))
from bench import preprocess  # mesmo pré-processamento usado na medição

ROOT = Path(__file__).resolve().parents[1]


class SardCalib(CalibrationDataReader):
    def __init__(self, imgs, imgsz, input_name):
        self.it = iter(imgs)
        self.imgsz, self.name = imgsz, input_name

    def get_next(self):
        p = next(self.it, None)
        return None if p is None else {self.name: preprocess(str(p), self.imgsz)[0]}


def copy_metadata(src: Path, dst: Path):
    """O Ultralytics lê stride/names/imgsz dos metadados do ONNX; a quantização os descarta."""
    a, b = onnx.load(str(src)), onnx.load(str(dst))
    del b.metadata_props[:]
    for p in a.metadata_props:
        b.metadata_props.add(key=p.key, value=p.value)
    onnx.save(b, str(dst))


def main(a):
    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    train_imgs = sorted((ROOT / "data/sard/images/train").iterdir())
    calib_imgs = [train_imgs[i] for i in rng.choice(len(train_imgs), a.calib, replace=False)]

    for s in a.imgsz:
        base = f"{a.name}_{s}"
        # ---- FP32
        p = Path(YOLO(a.weights).export(format="onnx", imgsz=s, simplify=True, device="cpu"))
        fp32 = out / f"{base}_fp32.onnx"
        shutil.move(p, fp32)
        print("FP32 ->", fp32)

        # ---- INT8 estático
        pre = out / f"{base}_pre.onnx"
        quant_pre_process(str(fp32), str(pre))
        g = onnx.load(str(pre)).graph
        inp = g.input[0].name
        head = max(int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model."))
        pref = f"/model.{head}/"
        exclude = [n.name for n in g.node if n.name.startswith(pref) and "/cv" not in n.name
                   and "/one2one" not in n.name] if a.exclude_head else []
        print(f"  excluindo {len(exclude)} nós de decodificação de {pref} da quantização")
        int8 = out / f"{base}_int8.onnx"
        quantize_static(
            str(pre), str(int8), SardCalib(calib_imgs, s, inp),
            quant_format=QuantFormat.QDQ, per_channel=True,
            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
            calibrate_method=getattr(CalibrationMethod, a.method),
            nodes_to_exclude=exclude,
        )
        pre.unlink()
        copy_metadata(fp32, int8)
        print("INT8 ->", int8)

        # ---- NCNN (para o Orange Pi)
        if a.ncnn:
            d = Path(YOLO(a.weights).export(format="ncnn", imgsz=s, device="cpu"))
            dst = out / f"{base}_ncnn_model"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.move(d, dst)
            print("NCNN ->", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 416, 320])
    ap.add_argument("--calib", type=int, default=200, help="nº de imagens de treino para calibração")
    ap.add_argument("--method", default="MinMax", choices=["MinMax", "Entropy", "Percentile"])
    ap.add_argument("--no-ncnn", dest="ncnn", action="store_false")
    ap.add_argument("--quantize-head", dest="exclude_head", action="store_false",
                    help="quantiza também a decodificação da cabeça (quebra os scores; só para demonstrar)")
    main(ap.parse_args())
