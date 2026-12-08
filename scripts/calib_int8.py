"""Testa calibrações do INT8 estático do ONNX Runtime a partir de um ONNX FP32 já exportado.

Mesma receita do make_variants.py (QDQ, pesos INT8 por canal, ativações UINT8, 200 imagens de treino,
decodificação da cabeça em FP32), mudando só:
  --method   MinMax (o atual) | Percentile | Entropy
  --first-fp32   deixa também a primeira convolução em FP32 (a entrada da rede é a mais sensível)
Saída: models/<base>_int8_<tag>.onnx, com tag = minmax | pct | ent, mais "_c0" se --first-fp32.

Uso: .venv/bin/python scripts/calib_int8.py --fp32 models/yolo26n_640_fp32.onnx --method Percentile
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).parent))
from make_variants import SardCalib, copy_metadata  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = {"MinMax": "minmax", "Percentile": "pct", "Entropy": "ent"}

ap = argparse.ArgumentParser()
ap.add_argument("--fp32", required=True)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--method", choices=list(TAG), default="Percentile")
ap.add_argument("--percentile", type=float, default=99.999)
ap.add_argument("--first-fp32", action="store_true")
ap.add_argument("--calib", type=int, default=200)
a = ap.parse_args()

fp32 = Path(a.fp32)
base = fp32.name.replace("_fp32.onnx", "")
out = fp32.parent / f"{base}_int8_{TAG[a.method]}{'_c0' if a.first_fp32 else ''}.onnx"

rng = np.random.default_rng(0)  # mesmas 200 imagens do make_variants.py
train_imgs = sorted((ROOT / "data/sard/images/train").iterdir())
calib_imgs = [train_imgs[i] for i in rng.choice(len(train_imgs), a.calib, replace=False)]

pre = out.with_name(out.stem + "_pre.onnx")
quant_pre_process(str(fp32), str(pre))
g = onnx.load(str(pre)).graph
inp = g.input[0].name
head = max(int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model."))
pref = f"/model.{head}/"
exclude = [n.name for n in g.node if n.name.startswith(pref) and "/cv" not in n.name and "/one2one" not in n.name]
if a.first_fp32:
    exclude.append(next(n.name for n in g.node if n.op_type == "Conv"))
# O ORT guarda as ativações de TODAS as imagens antes de montar o histograma (Percentile/Entropy):
# com 200 imagens em 640 isso passa de 16 GB e travou o PC. A opção CalibMaxIntermediateOutputs não
# resolveu, então a coleta é feita em blocos de 8 imagens; o histograma acumula entre os blocos.
from onnxruntime.quantization.calibrate import HistogramCalibrater  # noqa: E402
_orig = HistogramCalibrater.collect_data


class _Bloco:
    def __init__(self, itens): self.it = iter(itens)
    def get_next(self): return next(self.it, None)


def _collect_em_blocos(self, reader, bloco=8):
    while True:
        itens = [x for x in (reader.get_next() for _ in range(bloco)) if x is not None]
        if not itens:
            break
        _orig(self, _Bloco(itens))


HistogramCalibrater.collect_data = _collect_em_blocos
extra = {}
if a.method == "Percentile":
    extra["CalibPercentile"] = a.percentile
quantize_static(str(pre), str(out), SardCalib(calib_imgs, a.imgsz, inp),
                quant_format=QuantFormat.QDQ, per_channel=True,
                activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=getattr(CalibrationMethod, a.method),
                nodes_to_exclude=exclude, extra_options=extra)
pre.unlink()
copy_metadata(fp32, out)
print(f"{len(exclude)} nós em FP32 -> {out}")
