"""Exporta modelos para TensorRT (.engine), FP32 e FP16, para a RTX 4060 (referência local).

TensorRT compila o grafo inteiro em kernels fundidos e otimizados para ESTA GPU: elimina o overhead
de lançar centenas de operações pequenas do PyTorch "eager" com batch 1.
O .engine só roda na mesma GPU/versão de TensorRT em que foi gerado (por isso não vai para o git).

Uso: .venv/bin/python scripts/export_trt.py
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))  # sar_modules (modelo podado)
ROOT = Path(__file__).resolve().parents[1]

MODELOS = [
    ("runs/train/yolo26n_sard_640/weights/best.pt", "yolo26n", 640),
    ("runs/train/yolo26n_sard_1024/weights/best.pt", "yolo26n1024", 1024),
    ("runs/prune/yolo26n_sard_640_poda30_ft/weights/best.pt", "yolo26n_poda30", 640),
    ("runs/train/yolo26m_sard_640/weights/best.pt", "yolo26m", 640),
]

for w, name, s in MODELOS:
    for half in (False, True):
        p = Path(YOLO(ROOT / w).export(format="engine", imgsz=s, half=half, device=0, batch=1))
        dst = ROOT / "models" / f"{name}_{s}_{'fp16' if half else 'fp32'}.engine"
        shutil.move(p, dst)
        print("TRT ->", dst, f"{dst.stat().st_size / 2**20:.1f} MB")
