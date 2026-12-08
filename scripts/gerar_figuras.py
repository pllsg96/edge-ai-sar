"""Gera as figuras do README a partir dos CSVs de results/.

Uso: .venv/bin/python scripts/gerar_figuras.py
Saída: results/figuras/*.png

Qualidade, augmentation, calibração, bootstrap e nuvem são lidos dos CSVs.
Os tempos de ponta a ponta da borda vêm da Tabela 16 do relatório final
(docs/Relatorio_final_EdgeAI_SAR.pdf), que por sua vez resume
results/tempos_orangepi.csv, bench_orangepi_faixa.csv e orangepi_tempos_calib.csv.
"""
from pathlib import Path

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = Path(__file__).resolve().parent.parent / "results"
OUT = R / "figuras"
OUT.mkdir(exist_ok=True)

# Paleta categórica em ordem fixa (azul, laranja, verde-água) e tinta neutra
AZUL, LARANJA, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, GRADE = "#0b0b0b", "#52514e", "#e4e3de"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRADE,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False,
})


def media_dp(s):
    m, d = str(s).split("±")
    return float(m), float(d)


def salvar(fig, nome):
    fig.savefig(OUT / nome, facecolor="white")
    plt.close(fig)
    print("ok", OUT / nome)


# 1. Recall das variantes (média ± dp entre sementes)
seeds = pd.read_csv(R / "resumo_seeds.csv")
rotulos = {
    "m640 fp32": "m 640 FP32", "n1024 fp32": "n 1024 FP32",
    "n1024 int8 onnx": "n 1024 INT8 ONNX", "n640 fp32": "n 640 FP32",
    "n640 int8 onnx": "n 640 INT8 ONNX (MinMax)", "n640 ncnn int8": "n 640 INT8 NCNN",
    "m640 int8 onnx": "m 640 INT8 ONNX", "poda30 fp32": "n 640 poda 30%",
    "n416 nativo fp32": "n 416 nativo", "n320 nativo fp32": "n 320 nativo",
}
d = seeds[seeds.config.isin(rotulos)].copy()
d[["r", "dp"]] = d.R_conf.apply(lambda s: pd.Series(media_dp(s)))
calib = pd.read_csv(R / "resumo_calib.csv").set_index("tag")
r, dp = media_dp(calib.loc["pct_c0", "R_conf"])
d = pd.concat([d, pd.DataFrame([{"config": "rec", "r": r, "dp": dp}])])
rotulos["rec"] = "n 640 INT8 ONNX (percentil + 1ª conv FP32)"
d = d.sort_values("r")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
cores = [LARANJA if c == "rec" else AZUL for c in d.config]
ax.barh([rotulos[c] for c in d.config], d.r, xerr=d.dp, color=cores, height=0.6,
        error_kw={"ecolor": TINTA2, "elinewidth": 1, "capsize": 2})
for y, (v, e) in enumerate(zip(d.r, d.dp)):
    ax.text(v + e + 0.008, y, f"{v:.3f}".replace(".", ","), va="center", fontsize=8, color=TINTA)
ax.set_xlim(0.4, 0.8)
ax.set_xlabel("Recall no teste do SARD (média ± desvio entre sementes)")
ax.grid(axis="y", visible=False)
ax.set_title("Qualidade das variantes (laranja = recomendada para a borda)", loc="left", fontsize=10)
salvar(fig, "recall_variantes.png")

# 2. Recall × FPS de ponta a ponta: borda × nuvem (Tabela 16 e bench_nuvem_hf_resumo.csv)
borda = [  # rótulo, recall médio, FPS ponta a ponta na Orange Pi
    ("n 640 INT8 ONNX (recomendado)", 0.673, 2.26),
    ("n 640 INT8 ONNX MinMax", 0.655, 2.40),
    ("n 640 FP32 NCNN", 0.687, 1.83),
    ("n 640 FP32 ONNX", 0.687, 1.48),
    ("n 416 nativo NCNN", 0.588, 3.86),
    ("n 320 nativo NCNN", 0.495, 5.57),
    ("n 1024 INT8 ONNX", 0.706, 1.00),
    ("m 640 INT8 ONNX", 0.674, 0.38),
    ("n 640 INT8 NCNN", 0.649, 1.93),
    ("n 1024 FP32 NCNN", 0.717, 0.72),
    ("m 640 FP32 ONNX", 0.730, 0.19),
]


def pareto(pontos):
    """Pontos não dominados (maior recall e maior FPS), do mais rápido ao mais lento."""
    fr, melhor = [], -1
    for rot, rc, fps in sorted(pontos, key=lambda p: -p[2]):
        if rc > melhor:
            fr.append((rot, rc, fps))
            melhor = rc
    return fr


fronteira = pareto(borda)

nuv = pd.read_csv(R / "bench_nuvem_hf_resumo.csv")
sd = seeds.set_index("config")
rec = lambda cfg: media_dp(sd.loc[cfg, "R_conf"])[0]
rec_nuvem = {"m640": rec("m640 fp32"), "n640": rec("n640 fp32"), "m1024": 0.757}

# Estação, CPU (Ryzen 5 3400G, ONNX Runtime, 4 threads): FPS de ponta a ponta medido.
# Usa a rodada refeita com o PC ocioso (obs contém "refeito") quando existe; senão, todas as repetições.
cpu = pd.read_csv(R / "bench_desktop_cpu_faixa.csv")
cpu["arq"] = cpu.modelo.str.replace("models/", "", regex=False)
cpu_modelos = {  # arquivo -> (rótulo, configuração em resumo_seeds.csv)
    "yolo26m_640_fp32.onnx": ("m 640 FP32", "m640 fp32"),
    "yolo26m_640_int8.onnx": ("m 640 INT8", "m640 int8 onnx"),
    "yolo26n1024_1024_fp32.onnx": ("n 1024 FP32", "n1024 fp32"),
    "yolo26n1024_1024_int8.onnx": ("n 1024 INT8", "n1024 int8 onnx"),
    "yolo26n_640_fp32.onnx": ("n 640 FP32", "n640 fp32"),
    "yolo26n_640_int8.onnx": ("n 640 INT8", "n640 int8 onnx"),
    "yolo26n_poda30_640_fp32.onnx": ("n 640 poda 30%", "poda30 fp32"),
    "yolo26n_treino416_416_fp32.onnx": ("n 416 nativo", "n416 nativo fp32"),
    "yolo26n_treino320_320_fp32.onnx": ("n 320 nativo", "n320 nativo fp32"),
}
estacao_cpu = []
for arq, (rot, cfg) in cpu_modelos.items():
    d = cpu[cpu.arq == arq]
    if d.obs.str.contains("refeito").any():
        d = d[d.obs.str.contains("refeito")]
    estacao_cpu.append((rot, rec(cfg), 1000 / d.e2e_ms.mean()))

# Estação, GPU (RTX 4060, TensorRT FP16): só a inferência (entrada já na GPU), sem leitura da imagem.
gpu = pd.read_csv(R / "bench_gpu_faixa.csv")
gpu = gpu[(gpu.backend.str.startswith("TensorRT")) & (gpu.precisao == "FP16")]
gpu_modelos = {"yolo26n_640_fp16": ("n 640", "n640 fp32"), "yolo26n_poda30_640_fp16": ("n 640 poda 30%", "poda30 fp32"),
               "yolo26n1024_1024_fp16": ("n 1024", "n1024 fp32"), "yolo26m_640_fp16": ("m 640", "m640 fp32")}
estacao_gpu = []
for chave, (rot, cfg) in gpu_modelos.items():
    d = gpu[gpu.pesos.str.contains(chave + ".engine", regex=False)]
    if len(d):
        estacao_gpu.append((rot, rec(cfg), 1000 / d.infer_ms.mean()))

VIOLETA = "#6250d6"
# deslocamento dos rótulos que se sobreporiam
DESLOC = {"n 640 FP32 ONNX": ((0, -12), "center"), "n 640 FP32 NCNN": ((5, 2), "left"),
          "n 320 nativo NCNN": ((0, -12), "center"), "n 416 nativo NCNN": ((0, -12), "center"),
          "n 640 INT8 NCNN": ((0, -12), "center"), "n 1024 FP32 NCNN": ((-5, -12), "right"),
          "m 640 FP32 ONNX": ((3, -12), "left"), "n 640 INT8 ONNX MinMax": ((5, -6), "left"),
          "n 640 INT8 ONNX (recomendado)": ((-8, -12), "right"), "n 1024 INT8 ONNX": ((5, -3), "left"),
          "m 640 INT8 ONNX": ((0, -12), "center"),
          "nuvem m 640 CPU": ((0, 7), "center"), "nuvem m 640 GPU": ((5, -3), "left"),
          "nuvem n 640 CPU": ((0, -12), "center"), "nuvem m 1024 GPU": ((5, -3), "left"),
          "CPU m 640 FP32": ((0, 7), "center"), "CPU m 640 INT8": ((5, -3), "left"),
          "CPU n 1024 FP32": ((0, 7), "center"), "CPU n 1024 INT8": ((5, -3), "left"),
          "CPU n 640 FP32": ((5, -3), "left"), "CPU n 640 INT8": ((5, -6), "left"),
          "CPU n 640 poda 30%": ((5, -3), "left"), "CPU n 416 nativo": ((5, -3), "left"),
          "CPU n 320 nativo": ((5, -3), "left"),
          "GPU m 640": ((0, 7), "center"), "GPU n 1024": ((0, 7), "center"),
          "GPU n 640": ((0, 7), "center"), "GPU n 640 poda 30%": ((0, -12), "center")}


def rotular(ax, rot, x, y):
    off, ha = DESLOC.get(rot, ((5, -3), "left"))
    ax.annotate(rot, (x, y), xytext=off, textcoords="offset points", fontsize=7, color=TINTA, ha=ha)


fig, ax = plt.subplots(figsize=(11, 6))
ax.plot([f[2] for f in fronteira], [f[1] for f in fronteira], color=LARANJA, linewidth=2,
        linestyle="--", zorder=2, label="Fronteira de Pareto da borda")
for rot, rc, fps in borda:
    dest = "recomendado" in rot
    na_fronteira = any(rot == f[0] for f in fronteira)
    ax.scatter(fps, rc, s=110 if dest else 50, marker="^", color=LARANJA if dest else AZUL,
               alpha=1 if na_fronteira else 0.45, edgecolor="white", linewidth=1.2, zorder=3)
    if dest:
        ax.annotate(rot, (fps, rc), xytext=(4.2, 0.617), textcoords="data", fontsize=8, color=TINTA,
                    fontweight="bold", arrowprops={"arrowstyle": "-", "color": TINTA2, "linewidth": 0.8})
    elif na_fronteira:  # os dominados ficam claros e sem rótulo (estão na Tabela 4.1)
        rotular(ax, rot, fps, rc)
for rot, rc, fps in estacao_cpu:
    ax.scatter(fps, rc, s=45, marker="o", color=AQUA, edgecolor="white", linewidth=1.2, zorder=3)
    rotular(ax, "CPU " + rot, fps, rc)
for rot, rc, fps in estacao_gpu:
    ax.scatter(fps, rc, s=45, marker="o", color=VIOLETA, edgecolor="white", linewidth=1.2, zorder=3)
    rotular(ax, "GPU " + rot, fps, rc)
for _, row in nuv.iterrows():
    fps = 1000 / row.e2e_ms
    y = rec_nuvem[row.modelo]
    ax.scatter(fps, y, s=55, marker="o", facecolor="white", edgecolor=TINTA2, linewidth=1.5, zorder=3)
    rotular(ax, f"nuvem {row.modelo[0]} {row.modelo[1:]} {row.device.upper()}", fps, y)
ax.scatter([], [], marker="^", color=AZUL, label="Borda: Orange Pi Zero 3 (ponta a ponta)")
ax.scatter([], [], marker="o", color=AQUA, label="Estação: CPU Ryzen 5 3400G, ONNX Runtime (ponta a ponta)")
ax.scatter([], [], marker="o", color=VIOLETA, label="Estação: GPU RTX 4060, TensorRT FP16 (só inferência)")
ax.scatter([], [], marker="o", facecolor="white", edgecolor=TINTA2, label="Nuvem: HF ZeroGPU, chamada da placa (ponta a ponta)")
ax.set_xscale("log")
ticks = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
ax.set_xticks(ticks)
ax.set_xticklabels([str(t).replace(".", ",") for t in ticks])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_xlim(0.15, 2000)
ax.set_xlabel("FPS (escala log): ponta a ponta na borda, na CPU da estação e na nuvem; só inferência na GPU")
ax.set_ylabel("Recall médio no SARD")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2, fontsize=8)
ax.set_title("Fronteira de Pareto: recall × FPS nas três camadas (triângulos claros: variantes da borda dominadas)",
             loc="left", fontsize=10)
ax.set_ylim(0.47, 0.78)
salvar(fig, "pareto_recall_fps.png")

# 3. Nuvem: onde vai o tempo (servidor × rede + fila), com a borda para comparar
nuv = nuv.sort_values("e2e_ms")
rot = [f"nuvem {m[0]} {m[1:]} {dv.upper()}" for m, dv in zip(nuv.modelo, nuv.device)]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(rot, nuv.servidor_ms, color=AZUL, height=0.6, label="Servidor (decodificação, inferência, pós)")
ax.barh(rot, nuv.rede_fila_ms, left=nuv.servidor_ms, color=AQUA, height=0.6,
        label="Rede + fila", edgecolor="white", linewidth=2)
ax.barh(["borda n 640 INT8 ONNX (recomendado)"], [442], color=LARANJA, height=0.6,
        label="Borda: ponta a ponta na placa")
for y, v in enumerate(list(nuv.e2e_ms) + [442]):
    ax.text(v + 25, y, f"{v:,.0f} ms".replace(",", "."), va="center", fontsize=8, color=TINTA)
ax.set_xlabel("Tempo de ponta a ponta por imagem (ms)")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, 2500)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=3, fontsize=8)
ax.set_title("Na nuvem, a rede domina o tempo", loc="left", fontsize=10)
salvar(fig, "nuvem_tempo.png")

# 4. Bootstrap: diferenças pareadas de recall com IC 95%
b = pd.read_csv(R / "bootstrap_dif.csv")
b = b[b.metrica == "recall"].iloc[::-1]
nomes = {"n640_int8_minmax": "INT8 MinMax", "n640_int8_pct_c0": "INT8 pct+conv1",
         "n640_ncnn_int8": "INT8 NCNN", "n640_fp32": "n 640", "poda30_fp32": "poda 30%",
         "poda30_ncnn_int8": "poda 30% INT8 NCNN", "n416_fp32": "n 416", "n416_ncnn_int8": "n 416 INT8 NCNN",
         "n320_fp32": "n 320", "n320_ncnn_int8": "n 320 INT8 NCNN", "n1024_fp32": "n 1024", "m640_fp32": "m 640"}
lab = [" − ".join(nomes.get(p.strip(), p.strip()) for p in s.split("−")) for s in b.diferenca]
fig, ax = plt.subplots(figsize=(7.5, 4.8))
y = range(len(b))
cor = [AZUL if r_ else TINTA2 for r_ in b.real]
ax.hlines(y, b.ic95_inf, b.ic95_sup, color=cor, linewidth=2)
ax.scatter(b.valor, y, color=cor, s=40, zorder=3, edgecolor="white", linewidth=1.5)
ax.axvline(0, color=TINTA2, linewidth=1)
ax.set_yticks(list(y))
ax.set_yticklabels(lab, fontsize=8)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Δ recall em pontos percentuais (IC 95%, bootstrap pareado, 2.000 reamostragens)")
ax.set_title("Diferenças reais × ruído (cinza = intervalo contém o zero)", loc="left", fontsize=10)
salvar(fig, "bootstrap_recall.png")

# 5. Augmentation
a = pd.read_csv(R / "resumo_aug.csv")
a[["r", "dp"]] = a.R_conf.apply(lambda s: pd.Series(media_dp(s)))
ordem_aug = [("padrao", "Padrão", AZUL), ("aereo", "Aérea", LARANJA), ("nenhum", "Nenhuma", AQUA)]
cfgs = [("n640 fp32", "FP32"), ("n640 int8 onnx", "INT8 ONNX"), ("n640 ncnn int8", "INT8 NCNN")]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
w = 0.26
for i, (k, nome, c) in enumerate(ordem_aug):
    sub = a[a.aug == k].set_index("cfg").loc[[c_ for c_, _ in cfgs]]
    xs = [j + (i - 1) * w for j in range(len(cfgs))]
    ax.bar(xs, sub.r, w - 0.03, yerr=sub.dp, color=c, label=nome,
           error_kw={"ecolor": TINTA2, "elinewidth": 1, "capsize": 2})
ax.set_xticks(range(len(cfgs)))
ax.set_xticklabels([n for _, n in cfgs])
ax.set_ylim(0.4, 0.75)
ax.set_ylabel("Recall (média ± dp, 5 sementes)")
ax.grid(axis="x", visible=False)
ax.legend(title="Augmentation", fontsize=8, title_fontsize=8, ncol=3, loc="upper right")
ax.set_title("n 640: a augmentation padrão do Ultralytics é a melhor", loc="left", fontsize=10)
salvar(fig, "augmentation.png")
