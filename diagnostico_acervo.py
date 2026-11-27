# -*- coding: utf-8 -*-
"""
Diagnóstico do acervo frente ao banco de documentos atual (o "retrato" congelado).

Responde, sem chamar o Gemini:
  1) Quantas perguntas do acervo têm o documento esperado no banco? (pelo código, ex.: POP.CCIH.003)
  2) Entre as que têm, o documento está na MESMA VERSÃO (V.04, V.06...) ou numa versão diferente?
     Versão diferente = a resposta de referência do acervo pode estar desatualizada.
  3) Onde a busca falha de verdade: o documento está no banco mas não veio nas 50 páginas?

Usa data/acervo_limpo.csv e data/ranking_recuperacao.csv (gerado por medir_recuperacao.py).

Uso (da raiz do projeto, com o .venv ativo):
    python diagnostico_acervo.py
"""
import collections
import csv
import re

from app.pipeline import get_base

ACERVO = "data/acervo_limpo.csv"
RANKING = "data/ranking_recuperacao.csv"
COD = re.compile(r"(?<![A-Z0-9])[A-Z]{2,5}\.[A-Z0-9]{2,8}\.\d{3}(?!\d)")
VER = re.compile(r"(?<![A-Za-z])[Vv]\.?\s?(\d{1,2})(?=\D|$)")


def versao(nome):
    m = VER.search(nome)
    return int(m.group(1)) if m else None


def nome_no_texto(fonte, codigo):
    """Trecho da coluna 'fonte' do acervo que vai do código até o '.docx'/'.doc'."""
    m = re.search(re.escape(codigo) + r".*?\.docx?", fonte, flags=re.I | re.S)
    return m.group(0) if m else fonte


def grupo(qid):
    return "perguntas formais (1-74)" if int(qid) <= 74 else "perguntas de usuário (75-192)"


def main():
    base = get_base()
    nomes = sorted(set(base.fontes))
    versoes_banco = collections.defaultdict(set)
    for nome in nomes:
        for c in COD.findall(nome.upper()):
            v = versao(nome)
            versoes_banco[c].add(v)
    no_banco = set(versoes_banco)
    sem_codigo = [n for n in nomes if not COD.search(n.upper())]
    print(f"Documentos distintos no banco: {len(nomes)} | códigos reconhecidos: {len(no_banco)}")
    print(f"Documentos do banco sem código reconhecível no nome: {len(sem_codigo)}")
    for n in sem_codigo[:8]:
        print("   ", n[:100])

    acervo = {r["id"]: r for r in csv.DictReader(open(ACERVO, encoding="utf-8-sig"))}
    ranking = list(csv.DictReader(open(RANKING, encoding="utf-8-sig")))

    cont = collections.defaultdict(collections.Counter)
    ausentes = collections.Counter()
    versoes_dif = collections.defaultdict(set)     # código -> {(versão acervo, versão banco)}
    n_dif = collections.Counter()
    falhas = []
    for r in ranking:
        esperados = {c for c in r["esperados"].split(";") if c}
        presentes = esperados & no_banco
        fonte = acervo[r["id"]]["fonte"]
        if not presentes:
            cat = "A) documento esperado AUSENTE do banco"
            for c in esperados:
                ausentes[c] += 1
        else:
            # versão: compara a do acervo com as do banco para o(s) código(s) presentes
            dif = False
            comparavel = False
            for c in presentes:
                va = versao(nome_no_texto(fonte, c))
                vb = {v for v in versoes_banco[c] if v is not None}
                if va is not None and vb:
                    comparavel = True
                    if va not in vb:
                        dif = True
                        versoes_dif[c].add((va, max(vb)))
            if dif:
                for c in presentes:
                    n_dif[c] += 1
            pos = r["atual_pos_doc"]
            if pos == "":
                cat = "B) no banco, mas FORA das 50 páginas"
                falhas.append(r)
            elif int(pos) <= 5:
                cat = "C) no banco e nas 5 primeiras"
            else:
                cat = "D) no banco, entre a 6ª e a 50ª"
            cont["_versao"][("diferente" if dif else ("igual" if comparavel else "não comparável"))] += 1
        cont[grupo(r["id"])][cat] += 1
        cont["TOTAL"][cat] += 1

    categorias = sorted({c for g in cont for c in cont[g] if not g.startswith("_")})
    for g in ("TOTAL", "perguntas formais (1-74)", "perguntas de usuário (75-192)"):
        total = sum(cont[g].values())
        print(f"\n=== {g}: {total} perguntas ===")
        for c in categorias:
            n = cont[g][c]
            print(f"  {c:46} {n:4d}  ({n / total:5.1%})")

    v = cont["_versao"]
    tv = sum(v.values())
    print(f"\n=== Das {tv} perguntas cujo documento está no banco: versão do documento ===")
    print(f"  mesma versão do acervo:                     {v['igual']:4d}")
    print(f"  VERSÃO DIFERENTE (referência pode estar velha): {v['diferente']:4d}")
    print(f"  não dá para comparar (nome sem versão):      {v['não comparável']:4d}")

    print("\nCódigos com versão diferente (código: acervo -> banco, nº de perguntas):")
    for c, pares in sorted(versoes_dif.items(), key=lambda x: -n_dif[x[0]])[:20]:
        txt = ", ".join(f"V.{a:02d} -> V.{b:02d}" for a, b in sorted(pares))
        print(f"   {c}: {txt}  ({n_dif[c]} perguntas)")

    print("\nCódigos esperados que NÃO existem no banco (código: nº de perguntas afetadas):")
    for c, n in ausentes.most_common(25):
        print(f"   {c}: {n}")

    print("\nExemplos de B) o documento está no banco, mas a busca não o trouxe:")
    for r in falhas[:12]:
        print(f"   id {r['id']:>3} | esperado {r['esperados']:<14} | {r['pergunta'][:90]}")


if __name__ == "__main__":
    main()
