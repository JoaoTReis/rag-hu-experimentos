# Experimentos de recuperação do chatbot RAG "Acesso Fácil HU"

Este repositório reúne o código usado nos experimentos de recuperação do chatbot RAG
"Acesso Fácil HU". O chatbot responde perguntas sobre os POPs, protocolos e manuais
de um hospital universitário.

Os arquivos de código são cópias dos que rodam no servidor do projeto. Só dois foram
alterados, e apenas para retirar dados sensíveis (ver
[Alterações em relação ao servidor](#alterações-em-relação-ao-servidor)). Este README e o
`.gitignore` foram escritos para o repositório.

> **Os dados do hospital não estão aqui.** O repositório não traz os documentos
> (POPs, protocolos e manuais), o banco de chunks, as perguntas de avaliação, as
> respostas de referência, os registros de uso nem os resultados por pergunta.
> Para replicar os experimentos, é preciso ter acesso a esses dados e montá-los nos
> formatos descritos abaixo.

---

## O que cada arquivo faz

| Arquivo | Papel no experimento |
|---|---|
| `chunks_documentos_hubrasil_1.ipynb` | Lê os documentos `.docx`, divide o texto em chunks de até 180 tokens (sempre fechando no fim de uma frase, sem sobreposição), gera os embeddings com `intfloat/multilingual-e5-small` e grava tudo no PostgreSQL/pgvector. **É o primeiro passo: cria a base de embeddings.** |
| `app/pipeline.py` | Pipeline completo do chatbot. Contém a política de abandono pré-LLM (Fase 0), a recuperação híbrida com cosseno top 100, BM25 e RRF com k=60, e a fila de até 50 páginas sem repetição (Fase 1). Também contém o contexto incremental de 5 em 5 páginas enviado à LLM (Fase 2). Os scripts de medição importam as funções daqui. |
| `app/__init__.py` | Arquivo vazio que torna `app/` um pacote Python. |
| `medir_recuperacao_antigo.py` | Mede a qualidade da recuperação (Fase 1) **sem chamar a LLM**. Compara a busca atual com a variante que usa o prefixo `query:`. Gera o `ranking_vigente.csv`, usado pelo `avaliar_respostas.py`. |
| `medir_recuperacao.py` | Mede a recuperação sem chamar a LLM, comparando três variantes. A primeira usa **só a busca densa**. A segunda soma **densa, BM25 e RRF**, como o pipeline faz hoje. A terceira adiciona o **prefixo `query:`**. Calcula a posição do documento esperado na fila, os acertos @1, @3, @5, @10, @20 e @50, o MRR e a mediana. |
| `diagnostico_acervo.py` | Confere o acervo de perguntas frente ao banco. Mostra se o documento esperado de cada pergunta está no banco, se a versão bate e se a busca o trouxe. Também não chama a LLM. |
| `avaliar_respostas.py` | Avaliação de ponta a ponta: faz as perguntas ao pipeline completo, **chamando a LLM**, e verifica se o documento esperado entrou no contexto e foi citado. **Gasta créditos da API.** |
| `requirements.txt` | Dependências Python do projeto, cópia do servidor. |

---

## O que é preciso ter para replicar

### 1. Os documentos de origem
- Arquivos `.docx` dos POPs, protocolos e manuais, todos numa pasta. O notebook procura
  `.docx` em todas as subpastas.
- O nome de cada arquivo deve começar pelo código do documento, no formato
  `SIGLA.SETOR.NNN`, por exemplo `PRT.XXX.001 Nome do protocolo - V.02.docx`. Os scripts
  de medição identificam o documento por esse código, com a expressão regular
  `[A-Z]{2,5}\.[A-Z0-9]{2,8}\.\d{3}`.

### 2. PostgreSQL com pgvector
O notebook grava e o `app/pipeline.py` lê uma tabela com esta estrutura, conferida no
banco do projeto:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE chatbot_acessofacilhu (
    id            SERIAL PRIMARY KEY,
    nome_arquivo  VARCHAR(255),
    texto_chunk   TEXT,
    vector        VECTOR,        -- 384 dimensões (multilingual-e5-small)
    numero_tokens INTEGER,
    texto_pagina  TEXT
);
```

Uma forma rápida de subir o banco é a imagem oficial do pgvector:

```bash
docker run -d --name pgvector -e POSTGRES_PASSWORD=<sua_senha> -p 5432:5432 pgvector/pgvector:pg18
```

### 3. O acervo de perguntas (CSV)
Os scripts de medição leem um CSV em UTF-8 com estas colunas:

| Coluna | Conteúdo |
|---|---|
| `id` | identificador da pergunta |
| `pergunta` | texto da pergunta |
| `resposta_ref` | resposta de referência, usada para estimar qual página cobre a resposta |
| `fonte` | nome do(s) documento(s) de onde vem a resposta |
| `codigos_fonte` | código(s) do documento esperado, separados por `;` (ex.: `PRT.XXX.001;PRT.XXX.002`) |

Perguntas com `codigos_fonte` vazio são ignoradas. Na avaliação do TCC foram usadas 91
perguntas com documento esperado.

Caminhos esperados por padrão, relativos à raiz do repositório:
- `data/acervo_vigente.csv`, usado por `medir_recuperacao.py`, `medir_recuperacao_antigo.py` e `avaliar_respostas.py`;
- `data/acervo_limpo.csv` e `data/ranking_recuperacao.csv`, usados por `diagnostico_acervo.py`.

### 4. Variáveis de ambiente (arquivo `.env` na raiz)

```ini
# Banco
DB_HOST=localhost
DB_PORT=5432
DB_NAME=acessofacil
DB_USER=postgres
DB_PASS=<sua_senha>
DB_TABLE=chatbot_acessofacilhu

# Embeddings
EMBEDDING_MODEL=intfloat/multilingual-e5-small

# LLM via OpenRouter (só para avaliar_respostas.py)
OPENROUTER_API_KEY=<sua_chave>
OPENROUTER_MODEL=deepseek/deepseek-v4-flash-0731
OPENROUTER_FALLBACK_MODELS=
LLM_TIMEOUT=120

# Política de abandono
POLITICA_ABANDONO_ATIVA=1
# POLITICA_LIMIAR=        # vazio = usa o limiar calibrado (0,9126)
```

**Atenção:** o notebook `chunks_documentos_hubrasil_1.ipynb` **não** lê o `.env`. A
conexão com o banco (`DB_CONFIG`), a pasta dos documentos (`PASTA_DOCUMENTOS`) e a pasta
de cache do Hugging Face (`HF_HOME`) ficam na primeira célula de código e precisam ser
ajustadas antes de rodar.

---

## Passo a passo

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install python-docx jupyter    # usados pelo notebook, ausentes do requirements.txt
```

1. **Criar a base de embeddings.** Ajusta a primeira célula e roda todo o
   `chunks_documentos_hubrasil_1.ipynb`. Com `PULAR_JA_PROCESSADOS = True`, os arquivos
   que já estão na tabela não são inseridos de novo.
2. **Medir a recuperação: densa x densa+BM25+RRF x prefixo.**
   ```bash
   python medir_recuperacao.py data/acervo_vigente.csv data/ranking_densa_vs_hibrida.csv
   ```
3. **Medir a recuperação com o script anterior,** que gera o `ranking_vigente.csv`:
   ```bash
   python medir_recuperacao_antigo.py data/acervo_vigente.csv data/ranking_vigente.csv
   ```
4. **Diagnosticar o acervo** (opcional):
   ```bash
   python diagnostico_acervo.py
   ```
5. **Avaliar as respostas de ponta a ponta.** Este passo chama a LLM e gasta créditos.
   ```bash
   python avaliar_respostas.py --max 5     # teste com 5 perguntas
   python avaliar_respostas.py --todas     # todas as perguntas com documento no banco
   ```

Os passos 2, 3 e 4 não chamam nenhuma API e não alteram o banco: só leem os chunks e gravam
CSVs de resultado.

---

## Alterações em relação ao servidor

Seis arquivos estão idênticos aos do servidor: `medir_recuperacao.py`,
`medir_recuperacao_antigo.py`, `diagnostico_acervo.py`, `avaliar_respostas.py`,
`requirements.txt` e `app/__init__.py`. Os outros dois foram alterados só para retirar dados
sensíveis, sem mudar a lógica do código:

| Arquivo | O que mudou |
|---|---|
| `chunks_documentos_hubrasil_1.ipynb` | As saídas das células foram apagadas, porque listavam os nomes dos documentos do hospital. A senha do banco e os caminhos do servidor viraram os marcadores `<sua_senha>`, `<pasta_dos_documentos>` e `<pasta_cache_huggingface>`. |
| `app/pipeline.py` | A lista `TERMOS_CHAVE_DOMINIO`, com 2615 palavras extraídas dos documentos e que incluía nomes de pessoas, virou um conjunto vazio. Todo o resto está igual. |

**Consequência:** com `TERMOS_CHAVE_DOMINIO` vazio, o sinal D3 da política de abandono vale
sempre 1,0 e a política deixa de funcionar como foi calibrada. Os passos 2 a 4 não usam a
política, então não são afetados. No passo 5 (`avaliar_respostas.py`), desligue a política com
`POLITICA_ABANDONO_ATIVA=0`. Para usá-la, gere a sua lista com o YAKE (n=3, top=30 por
documento) sobre o seu corpus e recalibre.

---

## Política de abandono pré-LLM

A política está implementada em `app/pipeline.py`, na seção `FASE 0`. Ela é uma regressão
logística sobre três sinais padronizados por escore-z:
- **A1:** 1 − maior similaridade de cosseno;
- **B2:** escore de clareza simplificado (SCS);
- **D3:** fração das palavras da pergunta fora dos termos-chave do domínio, extraídos com YAKE.

Os parâmetros calibrados estão em `POLITICA_PARAMS` e são estes:
- pesos 1,30, 1,89 e 0,86;
- intercepto +2,77;
- limiar 0,9126, escolhido para aceitar 98% das perguntas válidas.

A calibração usou validação cruzada de 5 partições repetida 20 vezes.

**Limitação:** o notebook que calibrou esses parâmetros (`experimento_politicas_abandono.ipynb`)
e as perguntas fora do escopo usadas na calibração **não estão disponíveis**. Eram 97 de
saúde e administração, 40 gerais e 540 do MASSIVE pt-PT. Com este repositório é possível
**aplicar** a política calibrada e medir o efeito dela, mas não refazer a calibração. Os
termos-chave (`TERMOS_CHAVE_DOMINIO`) e as frequências do sinal B2 dependem do corpus. Se
os documentos mudarem, a calibração precisa ser refeita.

---

## Resultado de referência (91 perguntas, posição do documento esperado)

| Busca | @1 | @5 | @10 | @50 | MRR |
|---|---|---|---|---|---|
| Só densa (e5) | 39,6% | 69,2% | 78,0% | 91,2% | 0,525 |
| Densa + BM25 + RRF | 44,0% | 73,6% | 83,5% | 93,4% | 0,580 |

A versão híbrida melhorou 32 perguntas, piorou 18 e empatou 41 (teste do sinal, p = 0,065).
Com outro conjunto de documentos ou de perguntas, os números serão diferentes.
