"""Benchmark na RTX 4060 (referência local): latência, FPS e ENERGIA por inferência.

Energia: nesta placa o nvidia-smi mostra power.draw = N/A, mas o driver mantém um buffer de
amostras de potência a ~50 Hz (NVML_TOTAL_POWER_SAMPLES), lido aqui via pynvml.
  1. espera --settle s e mede a potência OCIOSA da GPU por --idle segundos (antes de carregar o modelo);
  2. roda N inferências (batch 1, já pré-processadas em memória da GPU) e amostra a potência;
  3. J/inferência total       = P_média × duração / N
     J/inferência incremental = (P_média − P_ociosa) × duração / N   ← o que a inferência custa a mais

Uso:
  .venv/bin/python scripts/bench_gpu.py --weights runs/train/yolo26n_sard_640/weights/best.pt --imgsz 640
  .venv/bin/python scripts/bench_gpu.py --weights ... --half       # FP16 (PyTorch)
  .venv/bin/python scripts/bench_gpu.py --weights models/yolo26n_640_fp16.engine --imgsz 640   # TensorRT
"""
import argparse
import csv
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pynvml
import torch
from ultralytics.nn.autobackend import AutoBackend

sys.path.insert(0, str(Path(__file__).parent))
from bench import preprocess


def trt_version():
    try:
        import tensorrt
        return tensorrt.__version__
    except ImportError:
        return "?"


class PowerSampler(threading.Thread):
    def __init__(self, handle):
        super().__init__(daemon=True)
        self.h, self.samples, self.stop_ev = handle, [], threading.Event()
        self.last = 0

    def poll(self):
        try:
            _, s = pynvml.nvmlDeviceGetSamples(self.h, pynvml.NVML_TOTAL_POWER_SAMPLES, self.last)
        except pynvml.NVMLError_NotFound:
            return
        for x in s:
            if x.timeStamp > self.last:
                self.samples.append((x.timeStamp, x.sampleValue.uiVal / 1000))  # (µs, W)
                self.last = x.timeStamp

    def run(self):
        while not self.stop_ev.is_set():
            self.poll()
            time.sleep(0.5)
        self.poll()

    def stop(self):
        self.stop_ev.set()
        self.join()


def mean_power(handle, seconds):
    s = PowerSampler(handle)
    s.start()
    time.sleep(seconds)
    s.stop()
    return statistics.mean(w for _, w in s.samples), len(s.samples)


def main(a):
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(0)
    # 1) potência OCIOSA: antes de carregar qualquer coisa, depois de a GPU "esfriar" do teste anterior
    #    (logo após uma carga a GPU fica alguns segundos em alto clock; medir cedo superestima o repouso)
    time.sleep(a.settle)
    p_idle, n_idle = mean_power(h, a.idle)

    imgs = sorted(Path(a.images).glob("*.jpg"))[: a.preload]
    xs = [torch.from_numpy(preprocess(str(p), a.imgsz)[0]).to("cuda") for p in imgs]

    # AutoBackend do Ultralytics: mesmo caminho para .pt (PyTorch, conv+BN fundidos) e .engine (TensorRT).
    # Converte a entrada para FP16 sozinho quando o modelo é FP16.
    is_engine = a.weights.endswith(".engine")
    model = AutoBackend(a.weights, device=torch.device("cuda:0"), fp16=a.half and not is_engine)
    backend = f"TensorRT {trt_version()}" if is_engine else f"PyTorch {torch.__version__}"
    prec = ("FP16" if "fp16" in a.weights else "FP32") if is_engine else ("FP16" if a.half else "FP32")
    with torch.inference_mode():
        for i in range(a.warmup):
            model(xs[i % len(xs)])
        torch.cuda.synchronize()

        lat = []
        sampler = PowerSampler(h)
        sampler.start()
        t_ini = datetime.now()
        t0 = time.perf_counter()
        for i in range(a.n):
            t = time.perf_counter()
            model(xs[i % len(xs)])
            torch.cuda.synchronize()
            lat.append(time.perf_counter() - t)
        dur = time.perf_counter() - t0
        sampler.stop()

    p_load = statistics.mean(w for _, w in sampler.samples)
    row = {
        "data_hora": t_ini.isoformat(timespec="seconds"), "plataforma": torch.cuda.get_device_name(0),
        "pesos": a.weights, "imgsz": a.imgsz, "precisao": prec,
        "backend": backend, "n": a.n,
        "infer_ms": round(1000 * statistics.mean(lat), 2),
        "infer_p95_ms": round(1000 * sorted(lat)[int(.95 * len(lat))], 2),
        "infer_p5_ms": round(1000 * sorted(lat)[int(.05 * len(lat))], 2),
        "infer_mediana_ms": round(1000 * statistics.median(lat), 2),
        "infer_dp_ms": round(1000 * statistics.stdev(lat), 3),
        "fps": round(a.n / dur, 1),
        "P_ociosa_W": round(p_idle, 2), "P_carga_W": round(p_load, 2),
        "amostras_potencia": len(sampler.samples), "duracao_s": round(dur, 2),
        "J_por_inf_total": round(p_load * dur / a.n, 4),
        "J_por_inf_incremental": round((p_load - p_idle) * dur / a.n, 4),
        "obs": a.obs,
    }
    for k, v in row.items():
        print(f"{k:22s} {v}")
    if a.tempos:  # tempo de cada inferência, para a faixa p5–p95
        tp = Path(a.tempos); nv = not tp.exists()
        with open(tp, "a", newline="") as fh:
            w = csv.writer(fh)
            if nv:
                w.writerow(["data_hora", "pesos", "imgsz", "precisao", "i", "infer_ms", "obs"])
            for i, t in enumerate(lat):
                w.writerow([row["data_hora"], a.weights, a.imgsz, prec, i, round(1000 * t, 4), a.obs])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--half", action="store_true")
    ap.add_argument("--images", default="data/sard/images/test")
    ap.add_argument("--preload", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--idle", type=float, default=10, help="segundos medindo a potência ociosa")
    ap.add_argument("--settle", type=float, default=30, help="segundos de repouso antes de medir o ocioso")
    ap.add_argument("--out", default="results/bench_gpu.csv")
    ap.add_argument("--obs", default="")
    ap.add_argument("--tempos", default="", help="CSV opcional com o tempo de cada inferência")
    main(ap.parse_args())
