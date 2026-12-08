"""FPS ponta a ponta na Orange Pi: execução em série × pipeline em paralelo.

Série (como no bench.py): para cada imagem, ler + letterbox -> inferência -> NMS, uma de cada vez.
Pipeline: três etapas em threads, ligadas por filas de tamanho --fila (padrão 1; filas maiores só aumentam a espera):
  leitura/pré-processamento (1 thread, OpenCV com 1 thread)
  -> inferência (ONNX Runtime ou NCNN com --infer-threads)
  -> pós-processamento/NMS (1 thread)
Enquanto a rede processa a imagem k, a k+1 já está sendo lida e a k−1 filtrada. O OpenCV e o
ONNX Runtime/NCNN liberam o GIL nas partes pesadas, então as etapas rodam de fato ao mesmo tempo.

Mede: FPS = imagens / tempo total (vazão) e a latência de cada imagem (do início da leitura ao fim
do NMS), que no pipeline pode ser maior que na série, pois a imagem espera na fila.

Uso (na placa, dentro de edge_pacote/):
  python pipeline.py --model modelos/yolo26n_640_int8.onnx --modo serie --infer-threads 4
  python pipeline.py --model modelos/yolo26n_640_int8.onnx --modo pipeline --infer-threads 3
"""
import argparse
import csv
import os
import queue
import statistics
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from bench import NcnnBackend, OnnxBackend, postprocess, preprocess, read_temp_c

FIM = object()


def freq():
    try:
        return int(open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq").read()) // 1000
    except OSError:
        return ""


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]


def roda_serie(net, imgs, size, conf):
    lat = []
    for p in imgs:
        t0 = time.perf_counter()
        x, meta = preprocess(str(p), size)
        postprocess(net(x), meta, conf)
        lat.append((time.perf_counter() - t0) * 1000)
    return lat


def roda_pipeline(net, imgs, size, conf, fila=2):
    q1, q2 = queue.Queue(fila), queue.Queue(fila)
    lat = []

    def pre():
        for p in imgs:
            t0 = time.perf_counter()
            x, meta = preprocess(str(p), size)
            q1.put((t0, x, meta))
        q1.put(FIM)

    def inf():
        while (it := q1.get()) is not FIM:
            t0, x, meta = it
            q2.put((t0, net(x), meta))
        q2.put(FIM)

    def pos():
        while (it := q2.get()) is not FIM:
            t0, out, meta = it
            postprocess(out, meta, conf)
            lat.append((time.perf_counter() - t0) * 1000)

    ts = [threading.Thread(target=f) for f in (pre, inf, pos)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return lat


def main(a):
    cv2.setNumThreads(1)  # o pré-processamento fica num núcleo só; os outros ficam para a rede
    imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[: a.n]
    B = NcnnBackend if a.backend == "ncnn" else OnnxBackend
    net = B(a.model, a.infer_threads, ["CPUExecutionProvider"])
    x, _ = preprocess(str(imgs[0]), a.imgsz)
    for _ in range(a.warmup):
        net(x)
    for r in range(1, a.reps + 1):
        temp0 = read_temp_c()
        t0 = time.perf_counter()
        lat = roda_serie(net, imgs, a.imgsz, a.conf) if a.modo == "serie" else roda_pipeline(net, imgs, a.imgsz, a.conf, a.fila)
        dur = time.perf_counter() - t0
        row = dict(data_hora=datetime.now().isoformat(timespec="seconds"), modelo=a.model, backend=net.name,
                   imgsz=a.imgsz, modo=a.modo, infer_threads=a.infer_threads, n=len(lat),
                   fps=round(len(lat) / dur, 3), lat_media_ms=round(statistics.mean(lat), 1),
                   lat_p50_ms=round(pct(lat, 50), 1), lat_p95_ms=round(pct(lat, 95), 1),
                   temp_ini_C=temp0, temp_fim_C=read_temp_c(), fila=a.fila if a.modo == "pipeline" else 0, freq_MHz=freq(), obs=f"rep {r}")
        print(row)
        novo = not os.path.exists(a.out)
        with open(a.out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if novo:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", choices=["onnx", "ncnn"], default="onnx")
    ap.add_argument("--images", default="imagens")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--modo", choices=["serie", "pipeline"], default="pipeline")
    ap.add_argument("--infer-threads", type=int, default=3)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--fila", type=int, default=1, help="tamanho das filas entre as etapas")
    ap.add_argument("--out", default="resultados/pipeline.csv")
    main(ap.parse_args())
