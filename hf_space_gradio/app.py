"""API de detecção (nuvem) para Hugging Face Spaces com ZeroGPU (SDK Gradio).

Endpoint /detect: entrada = (imagem em base64, modelo, device); saída = JSON com caixas e tempos.
  device="cpu": onnxruntime CPU no host do Space, mesmo pré/pós-processamento de scripts/bench.py.
  device="gpu": Ultralytics/PyTorch numa GPU ZeroGPU (alocada por chamada; inclui fila e anexação).
Chamada HTTP pura (sem gradio_client): ver edge/client_bench_gradio.py.
"""
import base64
import os
import platform
import time

import spaces  # tem que vir antes do torch no ZeroGPU
import cv2
import gradio as gr
import numpy as np

from bench_core import OnnxBackend, letterbox, postprocess

CONF = 0.25
# nome: (onnx, pt, imgsz)
CAT = {
    "m640": ("yolo26m_640_fp32.onnx", "yolo26m_640.pt", 640),
    "m1024": ("yolo26m_1024_fp32.onnx", "yolo26m_1024.pt", 1024),
    "n640": ("yolo26n_640_fp32.onnx", "yolo26n_640.pt", 640),
}
_onnx = {}
_pt = {}


def onnx_backend(k):
    if k not in _onnx:
        _onnx[k] = OnnxBackend(CAT[k][0], 0, ["CPUExecutionProvider"])
    return _onnx[k]


from ultralytics import YOLO  # noqa: E402

for k, (_, pt, _) in CAT.items():
    if os.path.exists(pt):
        _pt[k] = YOLO(pt)


def run_cpu(img, k):
    imgsz = CAT[k][2]
    t1 = time.perf_counter()
    lb, r, dx, dy = letterbox(img, imgsz)
    x = np.ascontiguousarray(lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
    t2 = time.perf_counter()
    be = onnx_backend(k)
    y = be(x)
    t3 = time.perf_counter()
    det = postprocess(y, (r, dx, dy), CONF)
    t4 = time.perf_counter()
    return det, {"pre": 1000 * (t2 - t1), "infer": 1000 * (t3 - t2), "post": 1000 * (t4 - t3)}, be.name


@spaces.GPU(duration=5)  # cota do ZeroGPU exige saldo >= duration; a inferência leva < 1 s
def run_gpu(img, k):
    import torch
    t0 = time.perf_counter()
    res = _pt[k].predict(img, imgsz=CAT[k][2], conf=CONF, device=0, verbose=False)[0]
    t1 = time.perf_counter()
    b = res.boxes
    det = np.concatenate([b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 5))
    sp = res.speed
    tempos = {"pre": sp["preprocess"], "infer": sp["inference"], "post": sp["postprocess"],
              "dentro_gpu": 1000 * (t1 - t0)}
    return det, tempos, f"ultralytics/torch {torch.__version__} {torch.cuda.get_device_name(0)}"


def detect(img_b64, modelo="m640", device="cpu"):
    t0 = time.perf_counter()
    buf = np.frombuffer(base64.b64decode(img_b64), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    t1 = time.perf_counter()
    if modelo not in CAT:
        raise gr.Error(f"modelo desconhecido: {modelo}")
    det, tempos, backend = (run_gpu if device == "gpu" else run_cpu)(img, modelo)
    t2 = time.perf_counter()
    tempos["decode"] = 1000 * (t1 - t0)
    tempos["total"] = 1000 * (t2 - t0)  # no gpu inclui fila + alocação do ZeroGPU
    return {"n": int(len(det)), "boxes": np.round(det[:, :4], 1).tolist(),
            "scores": np.round(det[:, 4], 4).tolist(), "modelo": modelo, "device": device,
            "backend": backend, "imgsz": CAT[modelo][2], "server_ms": tempos}


def health():
    import onnxruntime as ort
    return {"modelos": {k: {"onnx": os.path.exists(v[0]), "pt": k in _pt, "imgsz": v[2]} for k, v in CAT.items()},
            "cpu_count": os.cpu_count(), "cpu": platform.processor() or platform.machine(),
            "onnxruntime": ort.__version__, "conf": CONF}


with gr.Blocks(title="SAR person detector") as demo:
    gr.Markdown("## Detector de pessoas (SAR) — API para o benchmark da nuvem")
    with gr.Row():
        b64 = gr.Textbox(label="imagem em base64", lines=2)
        modelo = gr.Dropdown(list(CAT), value="m640", label="modelo")
        device = gr.Radio(["cpu", "gpu"], value="cpu", label="device")
    out = gr.JSON(label="saída")
    gr.Button("Detectar").click(detect, [b64, modelo, device], out, api_name="detect")
    gr.Button("Health").click(health, None, out, api_name="health")

demo.queue(default_concurrency_limit=1).launch(show_error=True)
