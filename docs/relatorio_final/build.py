"""Monta o relatório final a partir de fonte.html e numeros_borda.json e imprime o PDF.

Uso: python docs/relatorio_final/build.py
Saída: docs/Relatorio_final_EdgeAI_SAR.html e docs/Relatorio_final_EdgeAI_SAR.pdf

Os números da Orange Pi que dependem da sessão de medida (placa sem cooler em 01/12)
ficam como {{TOKEN}} na fonte e são trocados pelos valores de numeros_borda.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
DOCS = AQUI.parent
fonte = (AQUI / "fonte.html").read_text(encoding="utf-8")
nums = {k: v for k, v in json.loads((AQUI / "numeros_borda.json").read_text(encoding="utf-8")).items()
        if not k.startswith("_")}

def troca(m):
    chave = m.group(1)
    if chave not in nums:
        sys.exit(f"token sem valor em numeros_borda.json: {chave}")
    return nums[chave]

html = re.sub(r"\{\{([A-Z0-9_]+)\}\}", troca, fonte)
saida_html = DOCS / "Relatorio_final_EdgeAI_SAR.html"
saida_pdf = DOCS / "Relatorio_final_EdgeAI_SAR.pdf"
saida_html.write_text(html, encoding="utf-8")
subprocess.run(["google-chrome", "--headless=new", "--no-pdf-header-footer", "--disable-gpu",
                f"--print-to-pdf={saida_pdf}", saida_html.as_uri()], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(saida_html)
print(saida_pdf)
