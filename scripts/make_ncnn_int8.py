"""Gera a versão INT8 (NCNN) de cada pasta models/*_ncnn_model, para o Orange Pi.

Usa as ferramentas oficiais do NCNN (compiladas em tools/ncnn-src/build):
  1. ncnn2table: calibração (mede a faixa das ativações de cada camada) com as MESMAS 200 imagens
     de treino do SARD usadas no ONNX INT8 (seed 0); método ACIQ.
     O método padrão do NCNN (KL) derrubou o recall@0,25 de 0,696 para 0,473 (mAP50 0,725 → 0,626);
     manter a cabeça em FP32 não ajudou. O ACIQ dá recall 0,692 e mAP50 0,713 (ver docs/decisoes.md D13);
  2. ncnn2int8: converte pesos para int8 e grava as escalas de ativação.
O NCNN só quantiza Convolution/ConvolutionDepthWise/InnerProduct e devolve a saída em FP32,
então a decodificação da cabeça (concat de caixas + scores) já fica em FP32, sem o problema do D8.

Saída: models/<nome>_int8_ncnn_model/ (mesmo formato de pasta que o Ultralytics lê).

Uso: .venv/bin/python scripts/make_ncnn_int8.py [--only yolo26n_640]
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools/ncnn-src/build/tools/quantize"


def main(a):
    rng = np.random.default_rng(0)  # mesma seleção do make_variants.py
    train = sorted((ROOT / "data/sard/images/train").iterdir())
    calib = [train[i] for i in rng.choice(len(train), a.calib, replace=False)]
    lst = ROOT / "models/calib_ncnn.txt"
    lst.write_text("\n".join(str(p) for p in calib) + "\n")

    for d in sorted((ROOT / "models").glob("*_ncnn_model")):
        if "_int8_" in d.name or (a.only and not d.name.startswith(a.only + "_ncnn")):
            continue
        s = int(next(t for t in d.name.split("_") if t.isdigit() and t in ("1024", "640", "416", "320")))
        out = d.with_name(d.name.replace("_ncnn_model", "_int8_ncnn_model"))
        out.mkdir(exist_ok=True)
        table = out / "model.table"
        norm = 1 / 255
        subprocess.run([str(TOOLS / "ncnn2table"), str(d / "model.ncnn.param"), str(d / "model.ncnn.bin"),
                        str(lst), str(table), "mean=[0,0,0]", f"norm=[{norm},{norm},{norm}]",
                        f"shape=[{s},{s},3]", "pixel=RGB", "thread=8", f"method={a.method}"],
                       check=True, capture_output=True)
        subprocess.run([str(TOOLS / "ncnn2int8"), str(d / "model.ncnn.param"), str(d / "model.ncnn.bin"),
                        str(out / "model.ncnn.param"), str(out / "model.ncnn.bin"), str(table)],
                       check=True, capture_output=True)
        for f in d.iterdir():  # metadata.yaml etc. (ignora __pycache__)
            if f.is_file() and not f.name.startswith("model.ncnn"):
                shutil.copy2(f, out / f.name)
        mb = lambda p: (p / "model.ncnn.bin").stat().st_size / 2**20
        print(f"NCNN INT8 -> {out.name}  ({mb(d):.1f} MB -> {mb(out):.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=int, default=200)
    ap.add_argument("--only", default="")
    ap.add_argument("--method", default="aciq", choices=["aciq", "kl", "eq"])
    main(ap.parse_args())
