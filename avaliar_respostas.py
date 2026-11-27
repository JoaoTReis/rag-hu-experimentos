# -*- coding: utf-8 -*-
"""
Avaliação de PONTA A PONTA: manda perguntas do acervo ao pipeline (com o Gemini) e grava,
lado a lado, a resposta do chatbot e a resposta de referência do acervo.

ATENÇÃO: este script GASTA cota do Gemini (uma pergunta que fecha na 1ª rodada gasta ~5 mil
tokens; perguntas que sobem até 50 páginas gastam bem mais). Por padrão roda só as perguntas
em que o documento esperado está no banco mas NÃO ficou entre as 5 primeiras páginas.

Uso (da raiz do projeto, com o .venv ativo):
    python avaliar_respostas.py              # só essas perguntas (as ~21 mais difíceis)
    python avaliar_respostas.py --max 5      # só as 5 primeiras, para testar
    python avaliar_respostas.py --todas      # todas as perguntas com documento no banco (~88)
    python avaliar_respostas.py --com-fora   # inclui as 3 perguntas cujo documento ficou FORA das 50
                                             # páginas (cada uma pode gastar ~180 mil tokens)

O arquivo de saída é gravado a cada pergunta; se o script for interrompido, é só rodar de novo
e ele continua de onde parou. As métricas desta rodada vão para data/metricas_avaliacao.csv
(para não misturar com as do uso normal do chatbot).
"""
import os
import sys

# precisa vir ANTES de importar o pipeline, que lê o METRICAS_CSV na importação
os.environ["METRICAS_CSV"] = "data/metricas_avaliacao.csv"

import csv
import logging
import re
import time

from app.pipeline import (get_base, responder, DadosIndisponiveisError, ServicoIndisponivelError)

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
logging.getLogger("acesso_facil_hu.rag").setLevel(logging.INFO)   # mostra cada iteração e cada nova tentativa

ACERVO = "data/acervo_vigente.csv"
RANKING = "data/ranking_vigente.csv"
SAIDA = "data/avaliacao_vigente.csv"
COD = re.compile(r"(?<![A-Z0-9])[A-Z]{2,5}\.[A-Z0-9]{2,8}\.\d{3}(?!\d)")
CAMPOS = ["id", "pergunta", "esperados", "esperado_no_contexto", "esperado_citado", "desfecho",
          "num_iteracoes", "paginas_utilizadas", "total_tokens", "resposta_chatbot",
          "fontes_chatbot", "resposta_ref", "fonte_ref", "erro"]


def codigos(lista):
    achados = set()
    for item in lista:
        achados |= set(COD.findall(str(item).upper()))
    return achados


def main():
    todas = "--todas" in sys.argv
    com_fora = "--com-fora" in sys.argv or todas
    limite = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None

    no_banco = codigos(set(get_base().fontes))
    acervo = {r["id"]: r for r in csv.DictReader(open(ACERVO, encoding="utf-8-sig"))}
    escolhidas = []
    for r in csv.DictReader(open(RANKING, encoding="utf-8-sig")):
        esp = {c for c in r["esperados"].split(";") if c}
        if not (esp & no_banco):
            continue
        pos = r["atual_pos_doc"]
        if todas or (pos == "" and com_fora) or (pos != "" and int(pos) > 5):
            escolhidas.append((r["id"], esp, int(pos) if pos else 999))
    escolhidas.sort(key=lambda x: x[2])      # as mais baratas primeiro; as '>50' por último
    escolhidas = [(q, e) for q, e, _ in escolhidas]
    if limite:
        escolhidas = escolhidas[:limite]

    feitas = set()
    if os.path.exists(SAIDA):
        antigas = list(csv.DictReader(open(SAIDA, encoding="utf-8-sig")))
        boas = [r for r in antigas if not r.get("erro")]
        if len(boas) != len(antigas):      # tira as linhas com ERRO para refazê-las
            with open(SAIDA, "w", newline="", encoding="utf-8-sig") as g:
                wr = csv.DictWriter(g, fieldnames=CAMPOS)
                wr.writeheader()
                wr.writerows(boas)
            print(f"{len(antigas) - len(boas)} pergunta(s) com erro na rodada anterior serão refeitas.")
        feitas = {r["id"] for r in boas}
    novo = not os.path.exists(SAIDA)
    print(f"{len(escolhidas)} perguntas selecionadas; {len(feitas)} já feitas antes.\n")

    with open(SAIDA, "a", newline="", encoding="utf-8-sig" if novo else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        if novo:
            w.writeheader()
        for qid, esp in escolhidas:
            if qid in feitas:
                continue
            a = acervo[qid]
            linha = {"id": qid, "pergunta": a["pergunta"], "esperados": ";".join(sorted(esp)),
                     "resposta_ref": a["resposta_ref"], "fonte_ref": a["fonte"]}
            try:
                r = responder(a["pergunta"])
                linha.update({
                    "esperado_no_contexto": "sim" if codigos(r["documentos_utilizados"]) & esp else "nao",
                    "esperado_citado": "sim" if codigos(r["fontes"]) & esp else "nao",
                    "desfecho": r["desfecho"], "num_iteracoes": r["num_iteracoes"],
                    "paginas_utilizadas": r["paginas_utilizadas"], "total_tokens": r["total_tokens"],
                    "resposta_chatbot": r["mensagem"], "fontes_chatbot": ";".join(r["fontes"]),
                })
            except (DadosIndisponiveisError, ServicoIndisponivelError, ValueError) as e:
                linha["erro"] = str(e)[:300]
            cota_acabou = "Cota diária" in linha.get("erro", "")
            if cota_acabou:
                print(f"id {qid:>3} | ERRO            | a COTA DIÁRIA do Gemini acabou. Parando aqui; "
                      f"rode de novo quando ela voltar (as já feitas ficam salvas).")
                break                      # não grava a linha: a pergunta será feita na próxima rodada
            w.writerow(linha)
            f.flush()
            print(f"id {qid:>3} | {linha.get('desfecho', 'ERRO'):<14} | "
                  f"iter={linha.get('num_iteracoes', '-')} | tokens={linha.get('total_tokens', '-')} | "
                  f"esperado citado: {linha.get('esperado_citado', '-')}")
            time.sleep(1)

    print(f"\nResultado em {SAIDA}")


if __name__ == "__main__":
    main()