# -*- coding: utf-8 -*-
"""
Mede a qualidade da RECUPERAÇÃO (Fase 1 do pipeline) com o acervo do coorientador.
NÃO chama o Gemini: só embeddings, BM25 e RRF. Custo de API = zero.
NÃO altera o chatbot nem o banco: só lê os chunks e grava um CSV de resultado.

Para cada pergunta do acervo, monta a fila de até 50 páginas e mede:

  - pos_doc    : posição da 1ª página que vem de um documento esperado
  - pos_pagina : posição da página (entre as dos documentos esperados) que MAIS cobre
                 o texto da resposta de referência. É uma aproximação: o acervo não diz
                 qual é a página certa, então usamos a sobreposição de palavras.
  - cobertura  : fração das palavras da resposta de referência presentes nessa página
                 (se for baixa, a posição da página é pouco confiável)

Compara três variantes da busca:
  densa          -> só similaridade de cosseno (e5), top 100 chunks -> páginas, SEM BM25 e SEM RRF
  densa+bm25     -> como o pipeline faz hoje: cosseno top 100 -> BM25 -> RRF -> páginas
  prefixo_query  -> igual a densa+bm25, mas a pergunta recebe o prefixo "query: " (convenção do e5)

A comparação "densa" x "densa+bm25" mostra se a fusão com BM25 (RRF) melhora a recuperação.

Uso (da raiz do projeto, com o .venv ativo):
    python medir_recuperacao.py
    python medir_recuperacao.py data/acervo_vigente.csv data/ranking_densa_vs_hibrida.csv
"""
import csv
import re
import sys
import unicodedata
from statistics import median

import numpy as np

from app.pipeline import (get_base, get_modelo, similaridades, montar_fila_paginas,
                          deduplicar_paginas, K_RECUPERACAO, MAX_PAGINAS)

ACERVO = sys.argv[1] if len(sys.argv) > 1 else "data/acervo_vigente.csv"
# Saída padrão NOVA, para não sobrescrever o data/ranking_vigente.csv antigo
SAIDA = sys.argv[2] if len(sys.argv) > 2 else "data/ranking_densa_vs_hibrida.csv"

COD = re.compile(r"(?<![A-Z0-9])[A-Z]{2,5}\.[A-Z0-9]{2,8}\.\d{3}(?!\d)")
STOP = {"para", "como", "deve", "pela", "pelo", "pelos", "pelas", "esta", "este", "isso",
        "essa", "esse", "entre", "sobre", "quando", "onde", "qual", "quais", "sendo",
        "devem", "podem", "pode", "deverao", "conforme", "assim", "ainda", "tambem"}
CORTES = (1, 3, 5, 10, 20, 50)


def codigos(texto):
    return set(COD.findall(str(texto).upper()))


def palavras(texto):
    t = unicodedata.normalize("NFD", str(texto).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return {w for w in re.findall(r"[a-z0-9]{4,}", t) if w not in STOP}


def cobertura(ref, pagina):
    return len(ref & pagina) / len(ref) if ref else 0.0


# ---- Como a pergunta vira vetor -------------------------------------------
def sims_atual(q, base):
    return similaridades(q, base)


def sims_prefixo(q, base):
    v = get_modelo().encode("query: " + q, normalize_embeddings=True)
    return base.matriz @ np.asarray(v, dtype=np.float32)


# ---- Como a fila de páginas é montada --------------------------------------
def fila_completa(q, base, fn_sims):
    """Pipeline atual: cosseno top 100 -> BM25 -> RRF -> páginas sem repetição."""
    return montar_fila_paginas(q, fn_sims(q, base))


def fila_so_densa(q, base, fn_sims):
    """Só busca densa: cosseno top 100 -> páginas sem repetição (sem BM25, sem RRF)."""
    sims = fn_sims(q, base)
    top = [int(i) for i in np.argsort(-sims)[:K_RECUPERACAO]]
    return deduplicar_paginas(top, base, MAX_PAGINAS)


# nome -> (como vetorizar a pergunta, como montar a fila)
VARIANTES = {
    "densa": (sims_atual, fila_so_densa),
    "densa+bm25": (sims_atual, fila_completa),
    "prefixo_query": (sims_prefixo, fila_completa),
}


def avaliar(pergunta, esperados, resposta_ref, base, variante):
    fn_sims, fn_fila = variante
    fila = fn_fila(pergunta, base, fn_sims)
    ref = palavras(resposta_ref)
    pos_doc, melhor = None, (-1.0, None)
    for pos, p in enumerate(fila, 1):
        cods = set()
        for f in p["fontes"]:
            cods |= codigos(f)
        if not (cods & esperados):
            continue
        if pos_doc is None:
            pos_doc = pos
        cob = cobertura(ref, palavras(p["texto"]))
        if cob > melhor[0]:
            melhor = (cob, pos)
    return pos_doc, melhor[1], max(melhor[0], 0.0)


def resumo(nome, posicoes, total):
    achadas = [p for p in posicoes if p is not None]
    linha = " ".join(f"@{k}={sum(1 for p in achadas if p <= k) / total:5.1%}" for k in CORTES)
    mrr = sum(1 / p for p in achadas) / total
    med = median(achadas) if achadas else float("nan")
    print(f"  {nome:22} {linha} | MRR={mrr:.3f} | mediana={med:.1f} | fora das 50={total - len(achadas)}")


def main():
    base = get_base()
    perguntas = []
    with open(ACERVO, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            esperados = {c for c in r["codigos_fonte"].split(";") if c}
            if esperados:
                perguntas.append((r["id"], r["pergunta"], r["resposta_ref"], esperados))
    print(f"{len(perguntas)} perguntas com documento esperado (as demais foram ignoradas)\n")

    resultados = {v: [] for v in VARIANTES}
    saida = []
    for i, (qid, q, ref, esp) in enumerate(perguntas, 1):
        linha = {"id": qid, "pergunta": q, "esperados": ";".join(sorted(esp))}
        for nome, variante in VARIANTES.items():
            pd_, pp, cob = avaliar(q, esp, ref, base, variante)
            resultados[nome].append((pd_, pp, cob))
            linha[f"{nome}_pos_doc"] = pd_ or ""
            linha[f"{nome}_pos_pagina"] = pp or ""
            linha[f"{nome}_cobertura"] = round(cob, 2)
        saida.append(linha)
        if i % 25 == 0:
            print(f"  ... {i}/{len(perguntas)}")

    with open(SAIDA, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(saida[0].keys()))
        w.writeheader()
        w.writerows(saida)

    n = len(perguntas)
    print("\n=== Posição do DOCUMENTO esperado na fila (quanto maior o % em @5, melhor) ===")
    for nome in VARIANTES:
        resumo(nome, [x[0] for x in resultados[nome]], n)

    print("\n=== Posição da PÁGINA que mais cobre a resposta de referência (aproximação) ===")
    for nome in VARIANTES:
        confiaveis = [x[1] for x in resultados[nome] if x[2] >= 0.5]
        print(f"  ({nome}: {len(confiaveis)} de {n} com cobertura >= 50%)")
        resumo(nome, confiaveis, max(len(confiaveis), 1))

    print(f"\nDetalhe por pergunta gravado em {SAIDA}")


if __name__ == "__main__":
    main()
