"""Mede a latência ponta a ponta da API no Space ZeroGPU (Gradio), só com requests.

Cada chamada = POST /gradio_api/call/detect (devolve event_id) + GET do resultado (SSE).
O tempo e2e cobre as duas etapas, como o cliente real faria.
Uso: python client_bench_gradio.py --url https://pllsg96-sar-detector.hf.space --images imagens \
         --modelo m640 --device cpu --n 100
Com HF_TOKEN no ambiente, as chamadas gpu contam na cota ZeroGPU da sua conta (maior que a anônima).
"""
import argparse, base64, csv, json, os, socket, statistics, time
from datetime import datetime
from pathlib import Path
import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--images", default="imagens")
ap.add_argument("--modelo", default="m640")
ap.add_argument("--device", default="cpu", choices=["cpu", "gpu"])
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--out", default="resultados/bench_nuvem_hf.csv")
ap.add_argument("--obs", default="")
a = ap.parse_args()

base = a.url.rstrip("/")
s = requests.Session()
if os.environ.get("HF_TOKEN"):
    s.headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"


def gradio(api, data):
    r = s.post(f"{base}/gradio_api/call/{api}", json={"data": data}, timeout=300)
    r.raise_for_status()
    eid = r.json()["event_id"]
    r = s.get(f"{base}/gradio_api/call/{api}/{eid}", timeout=300, stream=True)
    r.raise_for_status()
    ev = None
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:") and ev in ("complete", "error"):
            payload = line[5:].strip()
            if ev == "error":
                raise RuntimeError(f"erro no Space: {payload}")
            return json.loads(payload)[0]
    raise RuntimeError("resposta sem evento complete")


imgs = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
info = gradio("health", [])


erros = []


def call(p, tentativas=3):
    raw = p.read_bytes()
    b64 = base64.b64encode(raw).decode()
    for k in range(tentativas):
        t0 = time.perf_counter()
        try:
            out = gradio("detect", [b64, a.modelo, a.device])
            return 1000 * (time.perf_counter() - t0), out, len(raw)
        except Exception as e:  # erro do Space (ex.: cota ZeroGPU): registra, espera e tenta de novo
            erros.append(str(e)[:200])
            print(f"  aviso: {e}", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"falhou {tentativas}x seguidas; último erro: {erros[-1]}")


first = call(imgs[0])
for i in range(a.warmup):
    call(imgs[i % len(imgs)])
e2e, srv, inf, size = [], [], [], []
for i in range(a.n):
    t, o, b = call(imgs[i % len(imgs)])
    e2e.append(t); srv.append(o["server_ms"]["total"]); inf.append(o["server_ms"]["infer"]); size.append(b)

m = statistics.mean
row = {"data_hora": datetime.now().isoformat(timespec="seconds"), "url": base, "modelo": a.modelo,
       "device": a.device, "backend": first[1]["backend"], "imgsz": first[1]["imgsz"], "n": a.n,
       "primeira_chamada_ms": round(first[0], 1),
       "e2e_ms": round(m(e2e), 1), "e2e_p95_ms": round(sorted(e2e)[int(.95 * len(e2e))], 1),
       "servidor_ms": round(m(srv), 1), "infer_ms": round(m(inf), 1),
       "rede_fila_ms": round(m(e2e) - m(srv), 1), "kB_por_img": round(m(size) / 1024, 1),
       "fps_e2e": round(1000 / m(e2e), 2), "cpu_space": info.get("cpu_count"),
       "erros": len(erros), "cliente": socket.gethostname(), "obs": a.obs}
for k, v in row.items():
    print(f"{k:20s} {v}")
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
new = not out.exists()
with open(out, "a", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(row))
    if new: w.writeheader()
    w.writerow(row)
