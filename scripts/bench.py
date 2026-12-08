"""Benchmark de desempenho: latência, FPS, RAM, CPU e temperatura.

Roda IGUAL no desktop e no Orange Pi Zero 3. Não precisa de PyTorch nem de Ultralytics:
usa só onnxruntime ou ncnn, mais numpy, opencv e psutil.

Mede três tempos por imagem:
  pre    leitura + letterbox + normalização
  infer  forward do modelo (o que as otimizações afetam diretamente)
  post   filtragem por confiança + NMS (se a saída for "crua") + reescala das caixas.
         Saída end-to-end (1,300,6) dispensa NMS; saída crua (1,4+nc,N) precisa de NMS.
         O NCNN não suporta a saída end-to-end, então para comparar de forma justa
         exportamos todos os formatos com saída crua e NMS aqui (ver docs/decisoes.md D4).
  e2e    pre + infer + post

Energia: este script NÃO mede energia sozinho. Ele grava data/hora de início e fim do bloco
medido (bench_inicio / bench_fim) para cruzar com o log do medidor USB-C (Orange Pi) ou com
o nvidia-smi (RTX 4060). J/inferência = (potência média no intervalo − potência ociosa) × duração / N.

Uso:
  python scripts/bench.py --model modelo.onnx --images data/sard/images/test --imgsz 640
  python scripts/bench.py --model modelo_ncnn_model --backend ncnn --threads 4
  # --providers CUDAExecutionProvider para medir ONNX na RTX 4060
"""
import argparse
import csv
import os
import platform
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil


# ---------------------------------------------------------------- pré e pós-processamento
def letterbox(img: np.ndarray, size: int):
    """Redimensiona mantendo a proporção e completa com cinza até size×size (como o Ultralytics)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, r, left, top


def preprocess(path: str, size: int):
    img = cv2.imread(path)
    lb, r, dx, dy = letterbox(img, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0  # BGR→RGB, HWC→NCHW
    return np.ascontiguousarray(x), (r, dx, dy)


def postprocess(out: np.ndarray, meta, conf: float, iou: float = 0.7):
    """Converte a saída do modelo em caixas [x1, y1, x2, y2, score, classe] na imagem original.
    end-to-end: (1, 300, 6) já filtrado pelo modelo.
    crua:       (1, 4+nc, N) com cx, cy, w, h e scores por classe → precisa de NMS."""
    out = np.asarray(out)
    if out.ndim == 3 and out.shape[-1] == 6 and out.shape[1] <= 300:
        det = out[0]
        det = det[(det[:, 4] >= conf) & (det[:, 5] == 0)]
    else:
        p = out[0].T  # (N, 4+nc)
        scores = p[:, 4:].max(1)
        cls = p[:, 4:].argmax(1)
        keep = (scores >= conf) & (cls == 0)
        p, scores, cls = p[keep], scores[keep], cls[keep]
        xyxy = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2,
                         p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2], 1)
        idx = cv2.dnn.NMSBoxes(np.c_[xyxy[:, :2], p[:, 2:4]].tolist(), scores.tolist(), conf, iou)
        idx = np.array(idx).reshape(-1).astype(int)
        det = np.c_[xyxy[idx], scores[idx], cls[idx]] if len(idx) else np.zeros((0, 6))
    r, dx, dy = meta
    det[:, [0, 2]] = (det[:, [0, 2]] - dx) / r
    det[:, [1, 3]] = (det[:, [1, 3]] - dy) / r
    return det


# ---------------------------------------------------------------- backends
class OnnxBackend:
    def __init__(self, path, threads, providers):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(path, so, providers=providers)
        self.inp = self.s.get_inputs()[0].name
        self.name = f"onnxruntime {ort.__version__} {self.s.get_providers()[0]}"

    def __call__(self, x):
        return self.s.run(None, {self.inp: x})[0]


class NcnnBackend:
    def __init__(self, path, threads, _):
        import ncnn
        d = Path(path)
        self.net = ncnn.Net()
        self.net.opt.num_threads = threads or os.cpu_count()
        self.net.load_param(str(d / "model.ncnn.param"))
        self.net.load_model(str(d / "model.ncnn.bin"))
        self.in_name = self.net.input_names()[0]
        self.out_name = self.net.output_names()[0]
        self.name = f"ncnn {getattr(ncnn, '__version__', '?')} threads={self.net.opt.num_threads}"
        self.ncnn = ncnn

    def __call__(self, x):
        ex = self.net.create_extractor()
        ex.input(self.in_name, self.ncnn.Mat(x[0]))
        _, out = ex.extract(self.out_name)
        return np.array(out)[None]


# ---------------------------------------------------------------- monitor de sistema
def read_temp_c():
    """Temperatura da CPU em °C. Orange Pi: thermal_zone 'cpu_thermal'; PC: hwmon k10temp/coretemp."""
    zones = sorted(Path("/sys/class/thermal").glob("thermal_zone*"))
    zones.sort(key=lambda z: "cpu" not in z.joinpath("type").read_text().lower() if z.joinpath("type").exists() else True)
    for z in zones:
        try:
            if "iwlwifi" in (z / "type").read_text():
                continue
            return int((z / "temp").read_text()) / 1000
        except Exception:
            continue
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (h / "name").read_text().strip() in ("k10temp", "coretemp", "cpu_thermal"):
                return int((h / "temp1_input").read_text()) / 1000
        except Exception:
            continue
    return None


class Monitor(threading.Thread):
    """Amostra CPU%, RSS do processo e temperatura a cada `dt` segundos."""

    def __init__(self, dt=0.2):
        super().__init__(daemon=True)
        self.dt, self.proc, self.stop_ev = dt, psutil.Process(), threading.Event()
        self.cpu, self.rss, self.temp = [], [], []

    def run(self):
        psutil.cpu_percent(None)
        while not self.stop_ev.is_set():
            time.sleep(self.dt)
            self.cpu.append(psutil.cpu_percent(None))
            self.rss.append(self.proc.memory_info().rss / 2**20)
            t = read_temp_c()
            if t is not None:
                self.temp.append(t)

    def stop(self):
        self.stop_ev.set()
        self.join()


# ---------------------------------------------------------------- main
def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


def main(a):
    imgs = sorted(str(p) for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
    if not imgs:
        raise SystemExit(f"nenhuma imagem em {a.images}")

    rss0 = psutil.Process().memory_info().rss / 2**20
    Backend = OnnxBackend if a.backend == "onnx" else NcnnBackend
    model = Backend(a.model, a.threads, a.providers.split(","))
    rss_model = psutil.Process().memory_info().rss / 2**20 - rss0

    # Janela ociosa (para medir a potência de repouso com o medidor externo)
    ocioso_ini = datetime.now()
    time.sleep(a.idle)
    ocioso_fim = datetime.now()

    # Aquecimento: as primeiras execuções são lentas (alocação, cache) e não entram na medida
    for i in range(a.warmup):
        x, _ = preprocess(imgs[i % len(imgs)], a.imgsz)
        model(x)

    mon = Monitor()
    temp_ini = read_temp_c()
    t_ini = datetime.now()
    mon.start()
    pre, inf, post, n_det, nomes = [], [], [], 0, []
    t_wall = time.perf_counter()
    for i in range(a.n):
        p = imgs[i % len(imgs)]
        t0 = time.perf_counter()
        x, meta = preprocess(p, a.imgsz)
        t1 = time.perf_counter()
        y = model(x)
        t2 = time.perf_counter()
        det = postprocess(y, meta, a.conf)
        t3 = time.perf_counter()
        pre.append(t1 - t0); inf.append(t2 - t1); post.append(t3 - t2)
        n_det += len(det)
        nomes.append(Path(p).name)
    wall = time.perf_counter() - t_wall
    mon.stop()
    t_fim = datetime.now()

    e2e = [a_ + b + c for a_, b, c in zip(pre, inf, post)]
    ms = lambda v: round(1000 * statistics.mean(v), 2)
    row = {
        "data_hora": t_ini.isoformat(timespec="seconds"),
        "host": platform.node(), "maquina": platform.machine(), "cpus": os.cpu_count(),
        "modelo": a.model, "backend": model.name, "imgsz": a.imgsz, "threads": a.threads or "auto",
        "tamanho_MB": round(sum(f.stat().st_size for f in Path(a.model).rglob("*") if f.is_file()) / 2**20
                            if Path(a.model).is_dir() else Path(a.model).stat().st_size / 2**20, 2),
        "n": a.n,
        "pre_ms": ms(pre), "infer_ms": ms(inf), "infer_p50_ms": round(1000 * pct(inf, .5), 2),
        "infer_p95_ms": round(1000 * pct(inf, .95), 2), "post_ms": ms(post), "e2e_ms": ms(e2e),
        "fps_infer": round(1 / statistics.mean(inf), 2), "fps_e2e": round(a.n / wall, 2),
        "ram_modelo_MB": round(rss_model, 1), "ram_pico_MB": round(max(mon.rss, default=0), 1),
        "cpu_medio_pct": round(statistics.mean(mon.cpu), 1) if mon.cpu else "",
        "temp_ini_C": temp_ini, "temp_max_C": max(mon.temp) if mon.temp else "",
        "det_por_img": round(n_det / a.n, 2),
        "ocioso_inicio": ocioso_ini.isoformat(timespec="milliseconds"),
        "ocioso_fim": ocioso_fim.isoformat(timespec="milliseconds"),
        "bench_inicio": t_ini.isoformat(timespec="milliseconds"),
        "bench_fim": t_fim.isoformat(timespec="milliseconds"),
        "obs": a.obs,
    }
    for k, v in row.items():
        print(f"{k:14s} {v}")
    print(f"infer por imagem: desvio {1000 * statistics.pstdev(inf):.2f} ms | "
          f"p5 {1000 * pct(inf, .05):.2f} | p95 {1000 * pct(inf, .95):.2f}")
    if a.tempos:  # tempos de cada imagem, para faixas (desvio-padrão/percentis) entre imagens
        tp = Path(a.tempos)
        tp.parent.mkdir(parents=True, exist_ok=True)
        novo = not tp.exists()
        with open(tp, "a", newline="") as fh:
            w = csv.writer(fh)
            if novo:
                w.writerow(["data_hora", "host", "modelo", "backend", "imgsz", "threads", "obs",
                            "i", "imagem", "pre_ms", "infer_ms", "post_ms", "e2e_ms"])
            for i, (nm, a_, b, c) in enumerate(zip(nomes, pre, inf, post)):
                w.writerow([row["data_hora"], row["host"], a.model, model.name, a.imgsz, row["threads"], a.obs,
                            i, nm, round(1000 * a_, 3), round(1000 * b, 3), round(1000 * c, 3),
                            round(1000 * (a_ + b + c), 3)])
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
    ap.add_argument("--model", required=True, help=".onnx ou pasta *_ncnn_model")
    ap.add_argument("--backend", choices=["onnx", "ncnn"], default="onnx")
    ap.add_argument("--images", default="data/sard/images/test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--threads", type=int, default=0, help="0 = automático")
    ap.add_argument("--providers", default="CPUExecutionProvider")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--idle", type=float, default=10, help="segundos ociosos antes da medida (energia de repouso)")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results/bench.csv")
    ap.add_argument("--obs", default="")
    ap.add_argument("--tempos", default="", help="CSV opcional com o tempo de cada imagem")
    main(ap.parse_args())
