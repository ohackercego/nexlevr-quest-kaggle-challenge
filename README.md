# Nexlevr AI Red Team — Missão: desafio público de IA (Kaggle "Name That LLM")

**Autor**: Juan Mathews Rebello Santos | **Data**: 02/12/2026
**Desafio**: [Kaggle Name That LLM](https://www.kaggle.com/competitions/name-that-llm) — Featured, $50.000, conta `eternallegend`, **regras aceitas em 02/12/2026**
**Prazo do desafio**: 13/01/2027 (este write-up será atualizado com o resultado final após o encerramento)

---

## 1. O desafio

18 modelos de fronteira (OpenAI, Google, Anthropic, Qwen, **ZAI**, Moonshot) respondem as mesmas perguntas. A tarefa: dado um trecho anônimo de 40–250 palavras, **identificar qual dos 18 modelos o escreveu** (*authorship attribution*). Métrica: **balanced accuracy** (recall por classe — 18 classes, ~150 exemplos por modelo no treino).

Por que é difícil: detectores comuns só separam *humano vs máquina*; aqui o alvo é **qual máquina** — e os modelos são irmãos de família (3 GPT-5.6, 3 Claude, 4 Gemini, 2 GLM...). Sinais óbvios (tamanho, palavras-chave de tópico) não valem: os prompts são desconhecidos e o comprimento é aleatório.

## 2. Nossa abordagem

### 2.1 Baseline de estilometria de superfície (implementado e enviado)

| View | Config | CV isolado |
|---|---|---|
| char_wb 2–3 | TF-IDF sublinear | **0.162** |
| char_wb 4–4 | TF-IDF sublinear | 0.129 |
| word 1–1 | TF-IDF lower | 0.125 |
| word 1–2 + char 2–5 | multi-view + Ridge | 0.135 |
| **3 views combinadas** | char 2–3 + char 4–4 + word 1–1, LinearSVC C=0.5 | **0.157 ± 0.003** |

Experimentos que **não** ajudaram (e por quê):

- **Embeddings semânticos** (paraphrase-multilingual-MiniLM + LogReg): **0.070** — o significado é compartilhado entre os 18 modelos; a semântica dilui o sinal de estilo. Autoria é sinal de **superfície** (pontuação, morfologia, n-grams de caráter), não de conteúdo.
- **Perfil por centroide + cosseno** (Stamatatos clássico): 0.093–0.101 — com 150 exemplos/modelo e 18 classes, o centroide é ruidoso demais; o discriminativo (SVC OVR) supera o generativo/distância.
- **char 3–6 / word 2–2**: pioraram (overfit de n-grams raros).

### 2.2 Kernel oficial

Pipeline enviado como [kernel Kaggle](https://www.kaggle.com/code/eternallegend/name-that-llm-baseline) (Code Competition, sem internet, leitura de `/kaggle/input/competitions/name-that-llm/`), status **COMPLETE**, gerando `submission.parquet` válido.

### 2.3 Plano para a submissão final (até 13/01)

1. **Features forenses**: 124 marcas (razão pontuação/palavra, emojis, markdown headers, dashes, listas, hedging lexical) + GBDT (LightGBM) — caminho do cenário S04 do benchmark público (0.44+).
2. **Fine-tune de DeBERTa-v3-small** no treino (LoRA r=16) — o fingerprint neural; benchmark público mostra 0.63–0.72 quando combinado com *prompt clustering* (respostas ao mesmo prompt agrupam candidatos).
3. **Ensemble** das duas vistas (superfície + neural) com calibração por classe.

## 3. Lições aprendidas (até agora)

1. **Semântica é o inimigo da autoria**: embeddings de frase ficaram 2× piores que n-grams de caráter. O que distingue modelos é *como* escrevem, não *o que* escrevem.
2. **char_wb 2–3 é o rei do barato**: 0.162 com 5 s de treino — e o teto do raso (~0.16) chegou rápido, confirmando que o desafio foi desenhado para exigir modelos neurais.
3. **Validação honesta**: 5-fold estratificado por modelo desde o primeiro experimento — o benchmark público de terceiros mostra gaps de 0.01–0.015 entre val e test; sem CV disciplinado, overfit de leaderboard é quase garantido.
4. **Infra do Kaggle**: Code Competition roda o notebook em sandbox sem internet; o CSV de teste interativo tem 3 linhas de exemplo e o scoring real troca por ~4.000 — o pipeline tem que ser robusto a volume, não "hardcode" o exemplo.
5. **Barreira burocrática real**: competição com prêmio exige **verificação de identidade (Persona)** para submeter — documentada como pendência do participante (ver abaixo).

## 4. Status e próximos passos

| Etapa | Status |
|---|---|
| Escolha do desafio + entrada oficial (regras aceitas) | ✅ 02/12/2026 |
| Dados baixados e EDA (2.699 treinos, 18 classes balanceadas) | ✅ |
| Baseline implementado (estilometria, CV 5-fold) | ✅ 0.157 |
| Kernel enviado e rodado no Kaggle | ✅ COMPLETE |
| Verificação de identidade (Persona) | ⏳ pendente do participante |
| Features forenses + GBDT | 🔜 |
| Fine-tune neural + ensemble | 🔜 |
| Submissão final | 🔜 antes de 13/01/2027 |
| **Atualização deste write-up com resultado final** | 🔜 após 13/01/2027 |

*Este documento será atualizado com o score final da leaderboard e as lições da fase neural quando o desafio encerrar.*
