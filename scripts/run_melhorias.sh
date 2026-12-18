#!/usr/bin/env bash
# Plano de melhorias da R18 + IWT (fases 0 a 6): todos os experimentos e ablações num script só.
#
# Uso:   bash scripts/run_melhorias.sh [etapas]        ex.: bash scripts/run_melhorias.sh 0 3 4
#        sem argumento roda todas as etapas, em ordem (0 1 2 3 4 5 6).
#        DRY_RUN=1 bash scripts/run_melhorias.sh      só imprime os comandos.
# Rodar: nohup bash scripts/run_melhorias.sh > experiments/run_melhorias.log 2>&1 &
#
# Os treinos podem rodar a partir de uma cópia fixa do código (git worktree), para que editar o código
# durante a fila não afete os runs seguintes. Nesse caso, aponte EXP para o experiments/ do repositório:
#   EXP=/caminho/do/repo/experiments nohup bash scripts/run_melhorias.sh 1 > .../run_melhorias.log 2>&1 &
#
# Referência de todas as comparações: experiments/run_encoder/wunet_r18_s{0,1,2} (R18 + IWT).
# Runs cujo result.json já existe são pulados, então dá para retomar depois de uma queda.
# Uma etapa cujas flags ainda não existam no train.py é pulada com aviso.

cd "$(dirname "$0")/.."
PY=${PY:-$HOME/.conda/envs/wkan_eval/bin/python}
EXP=${EXP:-$PWD/experiments}
SEEDS=${SEEDS:-"0 1 2"}
DRY_RUN=${DRY_RUN:-0}
# Fase 6: preencha com as variantes vencedoras (uma flag por elemento; flags dependentes juntas, ex.:
# "--deep-sup --ds-guide"). Vazio = a etapa 6 só avisa e não treina.
BEST_FLAGS=()
BASE="--data data --variant wunet --bs 32 --encoder resnet18"     # = experiments/run_encoder/wunet_r18_s0/config.json
REF="R18+IWT=$EXP/run_encoder/wunet_r18"
GERAL=$EXP/run_melhorias_geral.log

# ---------------------------------------------------------------- estimativa de tempo
# ~19 s/época em 256 com a R18; early stopping entre as épocas 50 e 130 (16 a 41 min por run).
# Custo relativo a um run de R18 em 256 (medido): 384 ~2,3x; resnet34 ~1,2x; efficientnet_b3 ~1,5x; deep-sup ~1,03x;
# contorno ~1,05x; cor ~1,0x (palpites até a primeira época de cada fase ser medida).
n_seeds=$(wc -w <<< "$SEEDS")
estimate () {   # runs-equivalentes de R18 em 256 para as etapas pedidas
  awk -v et="$*" -v nb="${#BEST_FLAGS[@]}" -v ns="$n_seeds" 'BEGIN {
    c[1] = 2.3; c[2] = 1.2 + 1.5; c[3] = 2 * 1.03; c[4] = 2 * 1.05; c[5] = 3; c[6] = 1.5 * (1 + nb)
    n = split(et, e, " "); for (i = 1; i <= n; i++) u += c[e[i]]; printf "%.1f", u * ns }'
}

log () { if [ "$DRY_RUN" = 1 ]; then echo "# $*"; else echo "[$(date '+%F %T')] $*" | tee -a "$GERAL"; fi; }

has_flag () {   # has_flag <etapa> <flag>...: todas as flags precisam existir no train.py
  local et=$1; shift
  local help; help=$($PY train.py --help 2>/dev/null)
  for f in "$@"; do
    if ! grep -q -- "$f" <<< "$help"; then
      if [ "$DRY_RUN" = 1 ]; then log "(a flag $f ainda não existe no train.py: numa execução real a etapa $et seria pulada)"
      else log "etapa $et: a flag $f ainda não existe no train.py; etapa pulada"; return 1; fi
    fi
  done
}

run () {   # run <pasta> <tag> <seed> [flags...]
  local dir=$1 tag=$2 s=$3; shift 3
  local out=$EXP/$dir name=wunet${tag}_s$s
  local cmd="$PY train.py $BASE --out $out --tag $tag --seed $s $*"
  if [ "$DRY_RUN" = 1 ]; then echo "$cmd"; return; fi
  if [ -f "$out/$name/result.json" ]; then log "pula $dir/$name (result.json existe)"; return; fi
  mkdir -p "$out"
  for tent in 1 2 3; do                          # nova tentativa se o processo cair (segfault etc.)
    log "início $dir/$name (tentativa $tent)"
    if $cmd >> "$out/$name.log" 2>&1; then log "fim $dir/$name"; return; fi
    log "!! falhou $dir/$name (tentativa $tent)"
  done
}

analyze () {   # analyze <pasta de saída> "rótulo=prefixo"...: compara com a R18 + IWT
  local out=$EXP/$1; shift
  local thr=""; $PY -m scripts.analyze_exps --help 2>/dev/null | grep -q -- "--thr" && thr="--thr val"
  local args=(--tta $thr --out "$out" --model "$REF")
  for m in "$@"; do args+=(--model "$m"); done
  if [ "$DRY_RUN" = 1 ]; then printf '%q ' "$PY" -m scripts.analyze_exps "${args[@]}"; echo; return; fi
  log "análise -> $out"
  $PY -m scripts.analyze_exps "${args[@]}" > "$out.log" 2>&1 || log "!! análise falhou ($out.log)"
}

seeds_loop () {   # seeds_loop <pasta> "<tag> <flags...>"...: para cada seed, roda todas as variantes
  local dir=$1; shift
  for s in $SEEDS; do
    for v in "$@"; do run "$dir" ${v%% *} "$s" $( [ "$v" != "${v#* }" ] && echo "${v#* }"); done
  done
}

# ---------------------------------------------------------------- etapas
etapa0 () {   # avaliação sem treino: limiar na grade nova, E1/E2/E3 com e sem TTA
  local cmd="$PY -m scripts.eval_extra --cache $EXP/cache_probs --out $EXP/eval_extra"
  if [ "$DRY_RUN" = 1 ]; then echo "$cmd"; return; fi
  log "etapa 0: eval_extra"; $cmd > "$EXP/eval_extra.log" 2>&1 || log "!! eval_extra falhou"
}

etapa1 () {   # resolução 384
  has_flag 1 --img-size || return
  seeds_loop run_fase1_res384 "_r18_384 --img-size 384"
  analyze analysis_fase1 "R18 384=$EXP/run_fase1_res384/wunet_r18_384"
}

etapa2 () {   # encoder mais forte (o --encoder daqui substitui o resnet18 do BASE)
  has_flag 2 resnet34 timm: || return
  seeds_loop run_fase2_encoder "_r34 --encoder resnet34" "_effb3 --encoder timm:efficientnet_b3"
  analyze analysis_fase2 "R34=$EXP/run_fase2_encoder/wunet_r34" "EffB3=$EXP/run_fase2_encoder/wunet_effb3"
}

etapa3 () {   # supervisão profunda, com e sem guia de máscara
  has_flag 3 --deep-sup --ds-guide || return
  seeds_loop run_fase3_deepsup "_r18_ds --deep-sup" "_r18_dsg --deep-sup --ds-guide"
  analyze analysis_fase3 "DS=$EXP/run_fase3_deepsup/wunet_r18_ds" "DS+guia=$EXP/run_fase3_deepsup/wunet_r18_dsg"
}

etapa4 () {   # loss de contorno simétrica
  has_flag 4 --contour-w || return
  seeds_loop run_fase4_contour "_r18_ct05 --contour-w 0.5" "_r18_ct10 --contour-w 1.0"
  analyze analysis_fase4 "Contorno 0,5=$EXP/run_fase4_contour/wunet_r18_ct05" "Contorno 1,0=$EXP/run_fase4_contour/wunet_r18_ct10"
}

etapa5 () {   # cor e contraste
  has_flag 5 --color-constancy --lab-enc1 --clahe-aug || return
  seeds_loop run_fase5_color "_r18_sog --color-constancy" "_r18_lab --lab-enc1" "_r18_clahe --clahe-aug"
  analyze analysis_fase5 "SoG=$EXP/run_fase5_color/wunet_r18_sog" "Lab=$EXP/run_fase5_color/wunet_r18_lab" \
          "CLAHE=$EXP/run_fase5_color/wunet_r18_clahe"
}

etapa6 () {   # combinação das vencedoras + leave-one-out + ensembles finais
  if [ ${#BEST_FLAGS[@]} -eq 0 ]; then log "etapa 6: BEST_FLAGS vazio (preencher depois da tabela das fases 1-5); pulada"; return; fi
  local all="${BEST_FLAGS[*]}"
  local v=("_r18_best $all") models=("Best=$EXP/run_fase6_final/wunet_r18_best")
  for f in "${BEST_FLAGS[@]}"; do                 # ablação: tira só a flag f
    local rest=() g
    for g in "${BEST_FLAGS[@]}"; do [ "$g" != "$f" ] && rest+=("$g"); done
    local nome; nome=$(echo "$f" | awk '{print $1}' | sed 's/^--//')
    v+=("_r18_best_sem_${nome} ${rest[*]}")
    models+=("Best sem ${nome}=$EXP/run_fase6_final/wunet_r18_best_sem_${nome}")
  done
  seeds_loop run_fase6_final "${v[@]}"
  analyze analysis_fase6 "${models[@]}"
  local B=$EXP/run_fase6_final/wunet_r18_best R=$EXP/run_encoder
  local cmd=("$PY" -m scripts.eval_extra --cache "$EXP/cache_probs" --out "$EXP/eval_extra_final"
             --model "Best=$B" --ensemble "Best=$B"
             --ensemble "Best+E3=$B,$R/wunet_r18,$R/unet_r18,$EXP/run_encdwt/wunet_r18_dwtiwt")
  if [ "$DRY_RUN" = 1 ]; then printf '%q ' "${cmd[@]}"; echo; return; fi
  log "etapa 6: eval_extra final"; "${cmd[@]}" > "$EXP/eval_extra_final.log" 2>&1 || log "!! eval_extra final falhou"
}

# ---------------------------------------------------------------- principal
ETAPAS=${*:-0 1 2 3 4 5 6}
treino=$(estimate $ETAPAS)
echo "etapas: $ETAPAS | seeds: $SEEDS | dry-run: $DRY_RUN | saída: $EXP"
echo "estimativa: ~$treino runs-equivalentes de R18 em 256 -> $(awk -v u="$treino" 'BEGIN {printf "%.0f a %.0f", u * 16 / 60, u * 41 / 60}') h de GPU (etapa 0: ~35 min)"
for e in $ETAPAS; do
  [ "$DRY_RUN" = 1 ] && echo "# --- etapa $e"
  "etapa$e"
done
[ "$DRY_RUN" = 1 ] || log "fila concluída: etapas $ETAPAS"
