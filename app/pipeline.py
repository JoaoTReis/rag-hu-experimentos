# -*- coding: utf-8 -*-
"""
Acesso Fácil HU — Pipeline RAG com construção incremental de contexto
E POLÍTICA DE ABANDONO PRÉ-LLM (versão 2 do rag_pipeline.py).

Diferença em relação ao rag_pipeline.py: antes de qualquer chamada ao Gemini, a pergunta
recebe um escore de "fora do escopo" calculado sem LLM. Se o escore passar do limiar, o
chatbot responde na hora que o assunto não está nos POPs e manuais (0 tokens) e não percorre
o contexto incremental até 50 páginas. Ver a seção "POLÍTICA DE ABANDONO" e o README.

Este módulo é a BASE do chatbot. Ele recebe uma pergunta e devolve a resposta
gerada pelo Gemini a partir dos POPs e manuais do hospital (tabela de chunks no
PostgreSQL gerada pelo notebook chunks_documentos_hubrasil.ipynb).

Diretriz de precisão: ao descrever procedimentos ou regras, o modelo é instruído
a verificar obrigatoriamente prazos, critérios de interrupção ou condições limites.

Fluxo
-----
Fase 0 — Política de abandono (sem LLM, < 1 ms além do embedding)
    escore = regressão logística sobre 3 sinais: similaridade máxima com o corpus (A1),
    clareza simplificada da pergunta frente ao corpus (B2, SCS) e cobertura de termos-chave
    do domínio (D3). escore > limiar  =>  resposta padrão de "fora do escopo".

Fase 1 — Recuperação híbrida (executada UMA vez por pergunta)
    1. Busca densa: similaridade de cosseno entre a pergunta e todos os chunks -> top 100
    2. BM25 sobre esses 100 chunks
    3. Fusão dos dois rankings por Reciprocal Rank Fusion (RRF, k=60)
    4. Cada chunk é trocado pelo texto da(s) página(s) de onde veio e as páginas
       REPETIDAS são eliminadas  =>  "fila de páginas" ordenada, com no máximo 50 páginas

Fase 2 — Contexto incremental (passo fixo de 5 páginas)
    Envia ao Gemini as 5 primeiras páginas. Se a resposta for "NÃO ENCONTRADO",
    envia 10, depois 15, 20, ... até o limite de 50 páginas. Para assim que o
    modelo encontrar a resposta.

Uso rápido
----------
    from rag_pipeline_politica_abandono import responder
    resultado = responder("Qual o tempo de precaução para bactéria multirresistente?")
    print(resultado["resposta"], resultado["fontes"])

    # ou pelo terminal:
    python rag_pipeline_politica_abandono.py "Qual o tempo de precaução para bactéria multirresistente?"

Configuração: variáveis de ambiente ou arquivo .env (ver .env.example e README.md).
"""

import os
import re
import csv
import json
import time
import random
import logging
import threading
import traceback
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import requests

try:  # .env é opcional
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger("acesso_facil_hu.rag")

# ---------------------------------------------------------------------------
# Configuração (credenciais SEMPRE fora do código, no .env)
# ---------------------------------------------------------------------------
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME", "postgres")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASS = os.getenv("DB_PASS", "")
DB_TABLE = os.getenv("DB_TABLE", "chatbot_acessofacilhu")

# --- Configuração da LLM (OpenRouter) ---
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
_OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct")

# Modelos de reserva no OpenRouter (separados por vírgula no .env)
# Exemplo no .env: OPENROUTER_FALLBACK_MODELS="google/gemini-2.5-flash,anthropic/claude-3.5-sonnet"
OPENROUTER_FALLBACK_MODELS = [
    m.strip() for m in os.getenv("OPENROUTER_FALLBACK_MODELS", "").split(",") if m.strip()
]

# Timeout para as requisições HTTP da LLM
TIMEOUT_REQUISICAO = int(os.getenv("LLM_TIMEOUT", "120"))

# --- Configuração de Embeddings ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

# Arquivo de métricas próprio desta versão (as colunas são diferentes das do rag_pipeline.py)
METRICAS_CSV = os.getenv(
    "METRICAS_CSV",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "metricas_politica_abandono.csv"),
)

# Política de abandono: liga/desliga e limiar (padrão = valor calibrado no experimento)
POLITICA_ABANDONO_ATIVA = os.getenv("POLITICA_ABANDONO_ATIVA", "1").strip().lower() not in ("0", "false", "nao", "não")
POLITICA_LIMIAR = float(os.getenv("POLITICA_LIMIAR", "nan"))   # nan = usa o limiar calibrado
MENSAGEM_ABANDONO = os.getenv(
    "MENSAGEM_ABANDONO",
    "Não encontrei esse assunto nos POPs e manuais do hospital. "
    "Se a pergunta for sobre um procedimento do hospital, tente descrevê-la com outras palavras.",
)

_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# ---- Parâmetros da metodologia (fixos; validados na avaliação com 91 perguntas) ----
K_RECUPERACAO = 100                      # chunks da busca por cosseno
RRF_K = 60                               # constante do Reciprocal Rank Fusion
PASSO = 5                                # incremento fixo de páginas por iteração
MAX_PAGINAS = 50                         # teto de páginas enviadas ao Gemini
STRING_NAO_ENCONTRADO = "NÃO ENCONTRADO"

# ---- Retry (independente do loop incremental) ----
MAX_TENTATIVAS = 5
BACKOFF_SEGUNDOS = [2, 4, 8, 16]         # espera antes das tentativas 2..5 (+ jitter)
ESPERA_MAXIMA_429 = 60                   # teto da espera sugerida pela API em 429
STATUS_RECUPERAVEIS = {429, 500, 502, 503, 504}

# Saída estruturada forçada do Gemini
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "resposta": {"type": "STRING"},
        "fontes": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["resposta", "fontes"],
}

# Conteúdo clínico (medicamentos, materiais perigosos, etc.) pode ser bloqueado
# pelos filtros padrão; por isso os filtros ficam desligados para este uso.
SAFETY_SETTINGS = [
    {"category": c, "threshold": "BLOCK_NONE"}
    for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
              "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
]


# ---------------------------------------------------------------------------
# Exceções
# ---------------------------------------------------------------------------
class DadosIndisponiveisError(Exception):
    """Não foi possível carregar os chunks do banco ou a busca não retornou nada."""


class ServicoIndisponivelError(Exception):
    """O Gemini não respondeu (falha persistente, credenciais, requisição inválida)."""


class ModeloIndisponivelError(ServicoIndisponivelError):
    """Falha de UM modelo (503 persistente, 404, cota esgotada): vale tentar o modelo de reserva."""


# ---------------------------------------------------------------------------
# NLTK (tokenização do BM25)
# ---------------------------------------------------------------------------
import nltk
from nltk.tokenize import word_tokenize

for _rec in ("punkt", "punkt_tab"):
    try:
        nltk.data.find(f"tokenizers/{_rec}")
    except LookupError:
        try:
            nltk.download(_rec, quiet=True)
        except Exception:  # noqa: BLE001
            pass


def _tokenizar(texto):
    return word_tokenize(str(texto).lower(), language="portuguese")


# ---------------------------------------------------------------------------
# Modelo de embeddings (carregado uma única vez, thread-safe)
# ---------------------------------------------------------------------------
_modelo = None
_modelo_lock = threading.Lock()


def get_modelo():
    global _modelo
    if _modelo is None:
        with _modelo_lock:
            if _modelo is None:
                from sentence_transformers import SentenceTransformer
                logger.info("Carregando modelo de embeddings: %s", EMBEDDING_MODEL)
                _modelo = SentenceTransformer(EMBEDDING_MODEL)
    return _modelo


# ===========================================================================
# Base de conhecimento (chunks do banco, carregados em memória UMA vez)
# ===========================================================================
class BaseConhecimento:
    """
    Guarda os chunks e a matriz de embeddings normalizada em memória.
    Assim cada pergunta não precisa ir ao banco nem recalcular nada além do
    embedding da própria pergunta.
    """

    def __init__(self, registros):
        # registros: [(id, texto_chunk, vector, texto_pagina, nome_arquivo), ...]
        self.ids = [r[0] for r in registros]
        self.textos_chunk = [r[1] or "" for r in registros]
        self.textos_pagina = [r[3] or "" for r in registros]
        self.fontes = [r[4] or "desconhecido" for r in registros]
        matriz = np.array([_parse_vetor(r[2]) for r in registros], dtype=np.float32)
        normas = np.linalg.norm(matriz, axis=1, keepdims=True)
        normas[normas == 0] = 1.0
        self.matriz = matriz / normas
        # Frequências dos termos no corpus (usadas pelo sinal B2 da política de abandono)
        from collections import Counter
        self.freq_termos = Counter(w for t in self.textos_chunk for w in _tokens_politica(t))
        self.total_termos = sum(self.freq_termos.values())
        self.carregado_em = datetime.now(timezone.utc).isoformat()

    def __len__(self):
        return len(self.ids)


def _parse_vetor(v):
    """Aceita o vetor como texto JSON/pgvector ("[0.1, ...]") ou como lista/array."""
    if isinstance(v, str):
        return json.loads(v)
    return list(v)


def _carregar_registros_do_banco():
    import psycopg2

    try:
        conexao = psycopg2.connect(host=DB_HOST, port=DB_PORT, database=DB_NAME,
                                   user=DB_USER, password=DB_PASS)
        with conexao, conexao.cursor() as cursor:
            cursor.execute(
                f"SELECT id, texto_chunk, vector, texto_pagina, nome_arquivo FROM {DB_TABLE} ORDER BY id"
            )
            registros = cursor.fetchall()
        conexao.close()
    except Exception as e:  # noqa: BLE001
        raise DadosIndisponiveisError(f"Erro ao buscar os chunks no banco: {e}") from e
    if not registros:
        raise DadosIndisponiveisError(f"A tabela {DB_TABLE} está vazia.")
    logger.info("%d chunks carregados de %s.", len(registros), DB_TABLE)
    return registros


_base = None
_base_lock = threading.Lock()


def get_base():
    """Retorna a base em memória, carregando do banco na primeira chamada."""
    global _base
    if _base is None:
        with _base_lock:
            if _base is None:
                _base = BaseConhecimento(_carregar_registros_do_banco())
    return _base


def recarregar_base():
    """Recarrega os chunks do banco (chamar depois de inserir/atualizar documentos)."""
    global _base
    nova = BaseConhecimento(_carregar_registros_do_banco())
    with _base_lock:
        _base = nova
    return len(nova)


# ===========================================================================
# FASE 1 — Recuperação híbrida + fila de páginas sem repetição
# ===========================================================================
def similaridades(query, base=None):
    """Cosseno entre a pergunta e todos os chunks (vetor do tamanho da base)."""
    base = base or get_base()
    q = get_modelo().encode(query, normalize_embeddings=True)
    return base.matriz @ np.asarray(q, dtype=np.float32)


def recuperar_chunks(query, base=None, sims=None):
    """
    Cosseno (top K_RECUPERACAO) -> BM25 -> RRF.
    Retorna os índices (posições na base) dos chunks na ordem final do RRF.
    `sims` pode ser passado para reaproveitar as similaridades já calculadas.
    """
    base = base or get_base()
    if sims is None:
        sims = similaridades(query, base)
    top_cos = list(np.argsort(-sims)[:K_RECUPERACAO])

    # BM25 sobre os chunks recuperados
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([_tokenizar(base.textos_chunk[i]) for i in top_cos])
    scores = bm25.get_scores(_tokenizar(query))
    top_bm25 = [i for i, _ in sorted(zip(top_cos, scores), key=lambda x: x[1], reverse=True)]

    # Reciprocal Rank Fusion
    rrf = defaultdict(float)
    for ranking in (top_cos, top_bm25):
        for rank, i in enumerate(ranking):
            rrf[i] += 1 / (RRF_K + rank)
    return [i for i, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)]


def _normalizar(texto):
    return re.sub(r"\s+", " ", str(texto or "")).strip()


def deduplicar_paginas(indices, base=None, limite=MAX_PAGINAS):
    """
    Converte os chunks (já ordenados) no texto das páginas de origem, SEM repetição.

    - Vários chunks da mesma página -> a página entra uma vez só.
    - Um chunk que atravessa páginas guarda o texto de "página 2 + página 3". Se a
      página 3 sozinha também aparecer, ela já está contida no bloco maior e é
      descartada; se o bloco maior vier depois, ele substitui as páginas que contém.
    - Páginas idênticas em documentos diferentes entram uma vez, com todas as fontes.
    A página assume a posição do chunk mais bem ranqueado. Retorna no máximo `limite` páginas:
        [{"texto": str, "fontes": [str], "chunk_ids": [int]}, ...]
    """
    base = base or get_base()
    paginas = []
    for i in indices:
        texto = _normalizar(base.textos_pagina[i] or base.textos_chunk[i])
        if not texto:
            continue
        fonte, cid = base.fontes[i], base.ids[i]

        # 1) Já contida numa página da fila: só registra a fonte/chunk.
        existente = next((p for p in paginas if texto in p["texto"]), None)
        if existente:
            if fonte not in existente["fontes"]:
                existente["fontes"].append(fonte)
            existente["chunk_ids"].append(cid)
            continue

        # 2) Contém páginas já na fila: substitui-as por este bloco maior.
        contidas = [k for k, p in enumerate(paginas) if p["texto"] in texto]
        nova = {"texto": texto, "fontes": [fonte], "chunk_ids": [cid]}
        for k in contidas:
            nova["fontes"] += [f for f in paginas[k]["fontes"] if f not in nova["fontes"]]
            nova["chunk_ids"] += paginas[k]["chunk_ids"]
        if contidas:
            pos = contidas[0]
            for k in reversed(contidas):
                del paginas[k]
            paginas.insert(pos, nova)
        else:
            if len(paginas) >= limite:
                continue  # fila cheia: só aceita páginas que absorvem outras (caso 2)
            paginas.append(nova)
    return paginas[:limite]


def montar_fila_paginas(query, sims=None):
    """Fase 1 completa: retorna a fila ordenada de páginas únicas (máx. MAX_PAGINAS)."""
    base = get_base()
    indices = recuperar_chunks(query, base, sims)
    fila = deduplicar_paginas(indices, base, MAX_PAGINAS)
    if not fila:
        raise DadosIndisponiveisError("A busca não retornou nenhuma página.")
    logger.info("Fila montada: %d chunks -> %d páginas únicas.", len(indices), len(fila))
    return fila


# ===========================================================================
# FASE 0 — POLÍTICA DE ABANDONO PRÉ-LLM
# ===========================================================================
# Origem dos parâmetros: experimento "Políticas de abandono pré-LLM" (notebook
# experimento_politicas_abandono.ipynb). 91 perguntas válidas do dataset contra 677 perguntas
# fora do escopo (97 de saúde/administração fora dos POPs, 40 gerais, 540 do MASSIVE pt-PT).
# Validação cruzada (5 partições x 20 repetições), limiar = aceitar 98% das perguntas válidas:
#   válidas rejeitadas ~2%; gerais bloqueadas ~95%; MASSIVE ~69%; saúde fora dos POPs ~34%.
# Referências: Hendrycks & Gimpel (ICLR 2017) para A1; He & Ounis (SPIRE 2004) para B2;
# Campos et al. (Information Sciences 2020, YAKE) para D3; Hauff, Azzopardi & Hiemstra
# (ECIR 2009) para a combinação por regressão.
# IMPORTANTE: os parâmetros valem para ESTE corpus e ESTE modelo de embeddings. Se os documentos
# mudarem muito ou o modelo for trocado, rode o experimento de novo e atualize este bloco.
POLITICA_PARAMS = {"features": ["A1_MaxSim", "B2_SCS", "D3_TermosChave"], "media": [0.13837641438779727, 12.850209925950866, 0.7243029470491434], "escala": [0.0174484424775782, 2.4942386171458604, 0.2683981621505076], "coef": [1.3032017126440292, 1.8901615397080267, 0.8627966903241509], "intercepto": 2.7744480917177663, "limiar": 0.9126278238935164, "b2_sem_termos": 19.66647541212323, "alvo_aceitacao": 0.98}

_SW_POLITICA = None


def _sem_acento(t):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def _tokens_politica(texto):
    """Tokenização usada no experimento: minúsculas, sem acento, sem stopwords, só alfanuméricos."""
    global _SW_POLITICA
    if _SW_POLITICA is None:
        from nltk.corpus import stopwords
        try:
            _SW_POLITICA = set(stopwords.words("portuguese"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            _SW_POLITICA = set(stopwords.words("portuguese"))
    return [w for w in word_tokenize(_sem_acento(str(texto).lower()), language="portuguese")
            if w.isalnum() and w not in _SW_POLITICA]


def avaliar_escopo(query, sims, base=None):
    """
    Calcula o escore de "fora do escopo" (probabilidade entre 0 e 1) e decide o abandono.
    Retorna {"abandonar": bool, "probabilidade": float, "limiar": float, "sinais": {...}}.
    """
    import math
    from collections import Counter
    base = base or get_base()
    p = POLITICA_PARAMS
    tq = _tokens_politica(query)

    a1 = 1.0 - float(np.max(sims))                                   # A1: 1 - maior cosseno
    if tq:                                                           # B2: clareza simplificada
        c, n = Counter(tq), len(tq)
        b2 = sum((f / n) * math.log2((f / n) / ((base.freq_termos.get(w, 0) + 0.5) / (base.total_termos + 0.5)))
                 for w, f in c.items())
    else:
        b2 = p["b2_sem_termos"]
    d3 = (1.0 - sum(w in TERMOS_CHAVE_DOMINIO for w in tq) / len(tq)) if tq else 1.0   # D3

    z = p["intercepto"] + sum(cf * (x - m) / s for cf, x, m, s in zip(p["coef"], (a1, b2, d3), p["media"], p["escala"]))
    prob = 1.0 / (1.0 + math.exp(-z))
    limiar = p["limiar"] if math.isnan(POLITICA_LIMIAR) else POLITICA_LIMIAR
    return {"abandonar": POLITICA_ABANDONO_ATIVA and prob > limiar, "probabilidade": prob, "limiar": limiar,
            "sinais": {"A1_MaxSim": a1, "B2_SCS": b2, "D3_TermosChave": d3}}


# ===========================================================================
# FASE 2 — Gemini com contexto incremental
# ===========================================================================
def _montar_prompt(query, paginas):
    contexto = "\n\n---\n\n".join(
        f"INÍCIO DO DOCUMENTO {n} (fonte: {'; '.join(p['fontes'])})\n{p['texto']}\nFIM DO DOCUMENTO {n}"
        for n, p in enumerate(paginas, 1)
    )
    return f"""Você é um assistente de IA especialista em documentos normativos (POPs, protocolos e manuais) \
de um hospital escola. Responda SOMENTE com base nos documentos fornecidos abaixo.

REGRAS OBRIGATÓRIAS:
1. Baseie-se EXCLUSIVAMENTE nos documentos fornecidos. NÃO use conhecimento próprio e NÃO especule.
2. Leia também as tabelas: as colunas aparecem separadas por " | ".
3. Ao descrever procedimentos ou regras, verifique obrigatoriamente se há prazos, critérios de interrupção ou condições limites (ex: 'até a alta', 'por 7 dias'). Não omita essas condições.
4. Se os documentos NÃO contiverem evidência suficiente para responder, o campo "resposta" deve \
conter EXATAMENTE: {STRING_NAO_ENCONTRADO} e o campo "fontes" deve ser uma lista vazia.
5. Se houver evidência, responda em português no campo "resposta" e liste em "fontes" os nomes \
EXATOS dos arquivos usados (como aparecem em "fonte:").

FORMATO DE SAÍDA (JSON obrigatório):
{{"resposta": "...", "fontes": ["nome_do_arquivo.docx"]}}

**Documentos para análise:**
{contexto}

**Pergunta do usuário:**
{query}
"""


def _espera_429(resp):
    """Lê o 429: devolve (segundos sugeridos, cota_diaria_esgotada)."""
    espera, diaria = None, False
    try:
        for det in resp.json().get("error", {}).get("details", []):
            tipo = det.get("@type", "")
            if tipo.endswith("RetryInfo"):
                espera = float(str(det.get("retryDelay", "0s")).rstrip("s") or 0)
            if tipo.endswith("QuotaFailure"):
                diaria = any("PerDay" in v.get("quotaId", "") for v in det.get("violations", []))
    except Exception:  # noqa: BLE001
        pass
    return espera, diaria


# ---------------------------------------------------------------------------
# Registro de falhas da API (evidência para reclamar com o fornecedor)
# ---------------------------------------------------------------------------
# Uma linha JSON por TENTATIVA que falhou, inclusive as que depois deram certo.
# Horário em UTC (Brasília = UTC-3). Defina FALHAS_API_JSONL vazio para desligar.
FALHAS_API_JSONL = os.getenv(
    "FALHAS_API_JSONL",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "falhas_api.jsonl"),
)
_falhas_lock = threading.Lock()


def registrar_falha_api(modelo, tentativa, tipo, status=None, detalhe="", tempo_s=None, tamanho_prompt=None):
    """Grava uma linha em FALHAS_API_JSONL. Nunca levanta exceção para o chamador."""
    if not FALHAS_API_JSONL:
        return
    try:
        registro = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "modelo": modelo,
            "tentativa": f"{tentativa}/{MAX_TENTATIVAS}",
            "tipo": tipo,
            "http_status": status,
            "detalhe": str(detalhe)[:1000],
            "tempo_s": None if tempo_s is None else round(tempo_s, 3),
            "tamanho_prompt_caracteres": tamanho_prompt,
        }
        with _falhas_lock:
            with open(FALHAS_API_JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps(registro, ensure_ascii=False) + "\n")
    except Exception as e:  # noqa: BLE001 — falha ao registrar não pode derrubar o chatbot
        logger.error("Falha ao gravar o registro de falha da API: %s", e)

def _chamar_openrouter_resiliente(prompt, model="meta-llama/llama-3.3-70b-instruct"):
    """
    Chama UM modelo no OpenRouter com saída JSON forçada e backoff exponencial.
    Retenta (até MAX_TENTATIVAS) em 429/5xx, timeout, erro de rede e JSON malformado.
    Retorna (parsed, texto_bruto, usage).
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Você é um assistente hospitalar preciso. Responda exclusivamente em formato JSON válido."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "response_format": {"type": "json_object"}  # Força resposta em JSON no OpenRouter
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "HTTP-Referer": "http://localhost:8000",  # Opcional para o OpenRouter
        "X-Title": "Acesso Facil HU"              # Opcional para o OpenRouter
    }
    n_prompt = len(prompt)

    ultima_falha = "desconhecida"
    for tentativa in range(1, MAX_TENTATIVAS + 1):
        espera = None
        t_ini = time.monotonic()
        try:
            resp = requests.post(f"{_OPENROUTER_BASE}/chat/completions", headers=headers,
                                 json=payload, timeout=TIMEOUT_REQUISICAO)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            ultima_falha = f"rede/timeout: {e}"
            registrar_falha_api(model, tentativa,
                                "timeout" if isinstance(e, requests.exceptions.Timeout) else "conexao",
                                None, e, time.monotonic() - t_ini, n_prompt)
        else:
            dt = time.monotonic() - t_ini
            if resp.status_code == 404:
                registrar_falha_api(model, tentativa, "http", 404, resp.text[:500], dt, n_prompt)
                raise ModeloIndisponivelError(f"Modelo '{model}' não encontrado no OpenRouter (HTTP 404).")
            if resp.status_code in (401, 403):
                registrar_falha_api(model, tentativa, "http", resp.status_code, resp.text[:500], dt, n_prompt)
                raise ServicoIndisponivelError(
                    f"Chave do OpenRouter inválida ou sem saldo (HTTP {resp.status_code}): {resp.text[:200]}")
            if resp.status_code == 429:
                registrar_falha_api(model, tentativa, "http_429", 429, resp.text[:500], dt, n_prompt)
                ultima_falha = "HTTP 429 (limite de requisições ou créditos esgotados)"
            elif resp.status_code in STATUS_RECUPERAVEIS:
                registrar_falha_api(model, tentativa, "http", resp.status_code, resp.text[:500], dt, n_prompt)
                ultima_falha = f"HTTP {resp.status_code}"
            elif not resp.ok:
                registrar_falha_api(model, tentativa, "http", resp.status_code, resp.text[:500], dt, n_prompt)
                raise ServicoIndisponivelError(
                    f"Erro não recuperável do OpenRouter (HTTP {resp.status_code}): {resp.text[:300]}")
            else:
                data = resp.json()
                choices = data.get("choices")
                if not choices:
                    registrar_falha_api(model, tentativa, "sem_candidatos", resp.status_code,
                                        f"data: {data}", dt, n_prompt)
                    raise ServicoIndisponivelError("OpenRouter não retornou escolhas de resposta.")
                try:
                    texto_bruto = choices[0]["message"]["content"].strip()
                    parsed = json.loads(texto_bruto)
                    if not isinstance(parsed, dict):
                        raise TypeError("JSON não é um objeto")
                    return parsed, texto_bruto, data.get("usage", {}) or {}
                except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
                    ultima_falha = f"resposta malformada: {e}"
                    registrar_falha_api(model, tentativa, "resposta_malformada", resp.status_code, e, dt, n_prompt)

        logger.warning("[%s] Tentativa %d/%d falhou (%s).", model, tentativa, MAX_TENTATIVAS, ultima_falha)
        if tentativa < MAX_TENTATIVAS:
            if espera is None:
                espera = BACKOFF_SEGUNDOS[tentativa - 1] + random.uniform(0, 1)
            time.sleep(min(espera, ESPERA_MAXIMA_429))

    raise ModeloIndisponivelError(
        f"Modelo '{model}' indisponível no OpenRouter após {MAX_TENTATIVAS} tentativas (última falha: {ultima_falha}).")

def gerar_resposta_gemini(prompt):
    """Tenta o modelo principal e, se indisponível, os modelos de reserva (na ordem)."""
    modelos = [OPENROUTER_MODEL] + [m for m in OPENROUTER_FALLBACK_MODELS if m != OPENROUTER_MODEL]
    ultima = None
    for model in modelos:
        try:
            parsed, texto_bruto, usage = _chamar_openrouter_resiliente(prompt, model)
            if model != OPENROUTER_MODEL:
                logger.warning("Resposta gerada pelo modelo de reserva '%s'.", model)
            return parsed, texto_bruto, usage, model
        except ModeloIndisponivelError as e:
            ultima = e
            logger.warning("Modelo '%s' indisponível: %s", model, e)
    raise ServicoIndisponivelError(f"Todos os modelos indisponíveis ({', '.join(modelos)}). Última falha: {ultima}")


def _eh_nao_encontrado(resposta):
    """Tolera variações de caixa, acento, espaços e pontuação ('Não encontrado.')."""
    t = _normalizar(resposta).upper().replace("NAO", "NÃO")
    t = re.sub(r"[^\w ]", "", t).strip()
    return t == "" or t.startswith(STRING_NAO_ENCONTRADO)


def _validar(parsed, paginas_enviadas):
    """Retorna (valida, resposta, fontes). Fontes que não foram enviadas ao modelo são descartadas."""
    resposta = _normalizar(parsed.get("resposta"))
    fontes = parsed.get("fontes") if isinstance(parsed.get("fontes"), list) else []
    enviadas = {f for p in paginas_enviadas for f in p["fontes"]}
    fontes = list(dict.fromkeys(str(f) for f in fontes if str(f) in enviadas))
    if _eh_nao_encontrado(resposta):
        return False, STRING_NAO_ENCONTRADO, []
    return True, parsed.get("resposta", "").strip(), fontes


def responder(query, aplicar_politica=True):
    """
    Executa a Fase 0 (política de abandono), a Fase 1 (uma vez) e a Fase 2
    (contexto incremental: 5, 10, ..., 50 páginas).

    `aplicar_politica=False` pula a Fase 0 (útil para testes ou para um botão
    "perguntar mesmo assim" na interface).

    Retorna um dict com:
        resposta (str | None)   -> None quando não encontrou ou quando abandonou
        mensagem (str)          -> texto para mostrar ao usuário (resposta, ou mensagem padrão)
        fontes (list[str])      -> arquivos citados pelo modelo
        desfecho                -> "encontrado" | "nao_encontrado" | "abandonado"
        politica                -> probabilidade de fora do escopo, limiar e sinais
        paginas_utilizadas      -> quantas páginas estavam no contexto da resposta final
        num_iteracoes, total_tokens, historico, ... (ver _montar_resultado)
    Levanta DadosIndisponiveisError (Fase 1) ou ServicoIndisponivelError (Fase 2).
    """
    query = _normalizar(query)
    if not query:
        raise ValueError("A pergunta está vazia.")

    t0 = time.monotonic()
    base = get_base()
    sims = similaridades(query, base)                 # embedding calculado uma única vez

    estado = {"historico": [], "tokens": [], "tokens_prompt": [], "modelo_usado": OPENROUTER_MODEL,
              "json_bruto": "", "resposta": None, "fontes": [], "fim": 0, "desfecho": None, "politica": None}

    # ---- Fase 0: política de abandono (sem LLM) ----
    if aplicar_politica:
        estado["politica"] = avaliar_escopo(query, sims, base)
        if estado["politica"]["abandonar"]:
            estado["desfecho"] = "abandonado"
            logger.info("Pergunta abandonada pela política (p=%.3f > %.3f).",
                        estado["politica"]["probabilidade"], estado["politica"]["limiar"])
            resultado = _montar_resultado(query, [], estado, time.monotonic() - t0)
            registrar_metricas(resultado)
            return resultado

    fila = montar_fila_paginas(query, sims)           # Fase 1 (no máx. 50 páginas únicas)
    total = len(fila)

    try:
        for fim in list(range(PASSO, total, PASSO)) + [total]:   # 5, 10, ..., total (<= 50)
            contexto = fila[:fim]
            parsed, texto_bruto, usage, modelo = gerar_resposta_gemini(_montar_prompt(query, contexto))
            valida, resposta, fontes = _validar(parsed, contexto)

            tok = int(usage.get("total_tokens") or usage.get("totalTokenCount") or 0)
            estado["tokens"].append(tok)
            estado["tokens_prompt"].append(
                int(usage.get("prompt_tokens") or usage.get("promptTokenCount") or 0)
            )
            estado.update(modelo_usado=modelo, json_bruto=texto_bruto, fim=fim)
            estado["historico"].append({"iteracao": len(estado["historico"]) + 1, "paginas": fim,
                                        "resultado": "encontrada" if valida else STRING_NAO_ENCONTRADO,
                                        "tokens": tok, "modelo": modelo})
            logger.info("Iteração %d · %d páginas · %s · tokens=%d", len(estado["historico"]), fim,
                        "ENCONTRADA" if valida else STRING_NAO_ENCONTRADO, tok)

            if valida:
                estado.update(desfecho="encontrado", resposta=resposta, fontes=fontes)
                break
        else:
            estado["desfecho"] = "nao_encontrado"
    except ServicoIndisponivelError as e:
        estado["desfecho"] = "falha_servico"
        registrar_metricas(_montar_resultado(query, fila, estado, time.monotonic() - t0, erro=str(e)))
        raise

    resultado = _montar_resultado(query, fila, estado, time.monotonic() - t0)
    registrar_metricas(resultado)
    return resultado


def _montar_resultado(query, fila, estado, tempo_total, erro=None):
    usadas = fila[:estado["fim"]]
    pol = estado.get("politica") or {}
    if estado["desfecho"] == "encontrado":
        mensagem = estado["resposta"]
    elif estado["desfecho"] == "abandonado":
        mensagem = MENSAGEM_ABANDONO
    else:
        mensagem = "Não encontrei essa informação nos POPs e manuais vigentes."
        
    chunk_ids = [
    c for p in usadas for c in p["chunk_ids"]
    ]

    logger.info(
        "DEBUG CHUNKS: paginas=%d, total_chunks=%d, ids=%s",
        len(usadas),
        len(chunk_ids),
        chunk_ids
    )
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "pergunta": query,
        "resposta": estado["resposta"],
        "mensagem": mensagem,
        "politica": pol,
        "politica_probabilidade": pol.get("probabilidade"),
        "politica_abandonou": bool(pol.get("abandonar")),
        "fontes": estado["fontes"],
        "desfecho": estado["desfecho"],
        "passo": PASSO,
        "num_iteracoes": len(estado["historico"]),
        "paginas_utilizadas": estado["fim"],
        "paginas_disponiveis": len(fila),
        "modelo_usado": estado["modelo_usado"],
        "total_tokens": int(sum(estado["tokens"])),
        "tokens_por_iteracao": estado["tokens"],
        "prompt_tokens_por_iteracao": estado["tokens_prompt"],
        "tempo_total_s": round(tempo_total, 3),
        "documentos_utilizados": sorted({f for p in usadas for f in p["fontes"]}),
        "chunk_ids_utilizados": [c for p in usadas for c in p["chunk_ids"]],
        "json_bruto_final": estado["json_bruto"],
        "historico": estado["historico"],
        "erro": erro,
    }


# ===========================================================================
# Métricas (CSV, append, thread-safe) — uma linha por pergunta
# ===========================================================================
_csv_lock = threading.Lock()

CAMPOS_CSV = [
    "timestamp", "pergunta", "resposta", "fontes", "desfecho", "politica_probabilidade", "politica_abandonou",
    "passo", "num_iteracoes",
    "paginas_utilizadas", "paginas_disponiveis", "modelo_usado", "total_tokens",
    "tokens_por_iteracao", "prompt_tokens_por_iteracao", "tempo_total_s",
    "documentos_utilizados", "chunk_ids_utilizados", "json_bruto_final", "historico_iteracoes", "erro",
]


def registrar_metricas(resultado):
    """Acrescenta uma linha ao CSV de métricas. Nunca levanta exceção para o chamador."""
    if not METRICAS_CSV:
        return
    try:
        linha = {
            **{k: resultado.get(k, "") for k in CAMPOS_CSV if k in resultado},
            "resposta": resultado.get("resposta") or "",
            "fontes": ";".join(resultado.get("fontes", [])),
            "tokens_por_iteracao": json.dumps(resultado.get("tokens_por_iteracao", [])),
            "prompt_tokens_por_iteracao": json.dumps(resultado.get("prompt_tokens_por_iteracao", [])),
            "documentos_utilizados": ";".join(resultado.get("documentos_utilizados", [])),
            "chunk_ids_utilizados": ";".join(str(i) for i in resultado.get("chunk_ids_utilizados", [])),
            "historico_iteracoes": json.dumps(resultado.get("historico", []), ensure_ascii=False),
            "erro": resultado.get("erro") or "",
        }
        linha.pop("historico", None)
        if resultado.get("politica_probabilidade") is not None:
            linha["politica_probabilidade"] = round(resultado["politica_probabilidade"], 4)
        with _csv_lock:
            novo = not os.path.exists(METRICAS_CSV) or os.path.getsize(METRICAS_CSV) == 0
            # utf-8-sig só na criação (BOM uma vez, para o Excel abrir com acentos)
            with open(METRICAS_CSV, "w" if novo else "a", newline="", encoding="utf-8-sig" if novo else "utf-8") as f:
                w = csv.DictWriter(f, fieldnames=CAMPOS_CSV, extrasaction="ignore")
                if novo:
                    w.writeheader()
                w.writerow(linha)
    except Exception as e:  # noqa: BLE001 — falha no CSV não pode derrubar o chatbot
        logger.error("Falha ao gravar métricas no CSV: %s", e)
        logger.debug(traceback.format_exc())

# ===========================================================================
# Termos-chave do domínio (D3): extraídos com YAKE (n=3, top=30 por documento) dos 358
# documentos do corpus, tokenizados como em _tokens_politica. Gerados pelo experimento.
# ===========================================================================
# ATENÇÃO (versão pública): a lista original, com 2615 palavras extraídas dos documentos do
# hospital, foi removida porque continha nomes de pessoas e dados internos. Gere a sua com o
# YAKE (n=3, top=30 por documento) sobre o seu corpus, tokenizada como em _tokens_politica.
# Com a lista vazia, o sinal D3 vale sempre 1,0 e a política fica descalibrada.
TERMOS_CHAVE_DOMINIO = frozenset()


# ===========================================================================
# Execução pelo terminal (teste rápido)
# ===========================================================================
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logger.setLevel(logging.INFO)
    pergunta = " ".join(sys.argv[1:]) or input("Pergunta: ")
    try:
        r = responder(pergunta)
    except (DadosIndisponiveisError, ServicoIndisponivelError) as e:
        print(f"\nERRO: {e}")
        sys.exit(1)
    print("\n" + "=" * 80)
    print("Resposta:", r["mensagem"])
    if r["politica"]:
        print(f"Política de abandono: p(fora do escopo) = {r['politica']['probabilidade']:.3f} "
              f"(limiar {r['politica']['limiar']:.3f}) -> {'ABANDONADA' if r['politica']['abandonar'] else 'segue'}")
    print("Fontes:  ", "; ".join(r["fontes"]) or "-")
    print(f"Páginas usadas: {r['paginas_utilizadas']} de {r['paginas_disponiveis']} · "
          f"iterações: {r['num_iteracoes']} · tokens: {r['total_tokens']} · {r['tempo_total_s']}s")