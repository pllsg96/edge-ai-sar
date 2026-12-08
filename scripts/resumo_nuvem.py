"""Resume results/bench_nuvem_hf.csv por cliente × rede × modelo × device (média das repetições).

A rede vem do rótulo passado ao rodar_bench_nuvem.sh (coluna obs, sem o " rep N"), ex.: "cabo", "wifi", "4g".
Uso: python scripts/resumo_nuvem.py [results/bench_nuvem_hf.csv]  ->  results/bench_nuvem_hf_resumo.csv
"""
import csv, re, statistics, sys
from collections import defaultdict
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "results/bench_nuvem_hf.csv")
rows = list(csv.DictReader(open(src)))
g = defaultdict(list)
for r in rows:
    rede = re.sub(r"\s*rep \d+$", "", r["obs"]).strip() or "?"
    g[(r["cliente"], rede, r["modelo"], r["device"])].append(r)

cols = ["e2e_ms", "e2e_p95_ms", "servidor_ms", "infer_ms", "rede_fila_ms", "fps_e2e", "primeira_chamada_ms"]
out = []
for (cli, rede, mod, dev), rs in sorted(g.items()):
    o = {"cliente": cli, "rede": rede, "modelo": mod, "device": dev, "reps": len(rs),
         "n_por_rep": rs[0]["n"], "backend": rs[0]["backend"], "erros": sum(int(r.get("erros") or 0) for r in rs)}
    for c in cols:
        v = [float(r[c]) for r in rs]
        o[c] = round(statistics.mean(v), 1)
    o["e2e_desvio"] = round(statistics.stdev([float(r["e2e_ms"]) for r in rs]), 1) if len(rs) > 1 else 0
    out.append(o)

dst = src.with_name(src.stem + "_resumo.csv")
with open(dst, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)
for o in out:
    print(f"{o['cliente'][:18]:18s} {o['rede']:8s} {o['modelo']:6s} {o['device']:4s} e2e {o['e2e_ms']:7.1f} ms "
          f"(±{o['e2e_desvio']}) servidor {o['servidor_ms']:6.1f} infer {o['infer_ms']:6.1f} rede+fila {o['rede_fila_ms']:7.1f}")
print("->", dst)
