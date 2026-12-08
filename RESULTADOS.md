# Resultados — WKAN-UNet para segmentação de lesões de pele (ISIC 2018, Task 1)

Valores em %, média ± desvio padrão entre 3 seeds (0, 1, 2). Dice e IoU são calculados por imagem e
depois tirada a média. Teste = 1000 imagens do teste oficial do ISIC 2018, limiar 0,5.
**Só compare linhas do mesmo experimento**: cada um usa uma divisão de dados diferente.

## Configuração comum a todos os experimentos

| item | valor |
|---|---|
| entrada | RGB 256×256, normalização ImageNet |
| augmentation | flip H/V, rot90, affine (escala 0,85–1,15, translação 5%, rotação ±30°), color jitter |
| otimizador | AdamW, lr 3e-4, weight decay 1e-4, grad clip 1,0 |
| schedule | cosine annealing por 150 épocas (lr mínimo 1e-6) |
| batch | 16 |
| largura base | C = 32 |
| perda | BCE + Dice |
| wavelet | db4, 1 nível, modo periodization |
| KAN | B-spline cúbica, grid_size 5 |
| bloco sem KAN | MLP+GELU com o mesmo nº de parâmetros do bloco KAN |
| atenção (quando usada) | 1 bloco de self-attention global (8 cabeças) no gargalo H/16 |
| EMA (quando usado) | decay 0,999 |

## Experimentos

| experimento | treino | validação | teste | parada | checkpoint / limiar |
|---|---|---|---|---|---|
| run_v3 | 2594 (treino oficial) | 100 (validação oficial) | 1000 | early stopping, patience 30 | melhor val dice / limiar escolhido na val |
| run_v4 | 2194 | 400 (separadas do treino oficial) | 1000 | early stopping, patience 30 | melhor val dice / limiar escolhido na val |
| run_final | 2694 (treino + val400 + val oficial) | — | 1000 | 150 épocas fixas | última época / 0,5 |

### run_v3 — validação oficial (100 imagens)

| arquitetura | wavelet | KAN | extras | params | val dice | test dice | test IoU |
|---|---|---|---|---|---|---|---|
| U-Net | não | não | — | 2.79 M | 88.62 ± 0.06 | 87.31 ± 0.34 | 79.86 ± 0.40 |
| KAN-UNet | não | sim | grid [−1, 1] | 2.79 M | 88.05 ± 0.41 | 87.54 ± 0.21 | 79.99 ± 0.18 |
| W-UNet | sim | não | — | 3.19 M | 89.22 ± 0.46 | 88.18 ± 0.52 | 80.85 ± 0.79 |
| WKAN-UNet | sim | sim | grid [−1, 1] | 3.19 M | 89.31 ± 0.39 | 88.47 ± 0.61 | 81.16 ± 0.78 |
| KAN-UNet | não | sim | grid [−2, 2] | 2.79 M | 88.11 ± 0.56 | 86.77 ± 0.75 | 78.96 ± 1.12 |
| WKAN-UNet | sim | sim | grid [−2, 2] | 3.19 M | 89.52 ± 0.13 | 88.35 ± 0.39 | 80.80 ± 0.63 |
| W-UNet | sim | não | atenção no gargalo | 3.71 M | 88.90 ± 0.53 | 87.88 ± 0.35 | 80.54 ± 0.53 |
| WKAN-UNet | sim | sim | grid [−2, 2], atenção no gargalo | 3.72 M | 89.87 ± 0.10 | 87.83 ± 0.17 | 80.19 ± 0.41 |

### run_v4 — validação de 400 imagens (base para as decisões)

| arquitetura | wavelet | KAN | extras | params | val dice | test dice | test IoU |
|---|---|---|---|---|---|---|---|
| U-Net | não | não | — | 2.79 M | 87.99 ± 0.06 | 86.79 ± 0.33 | 78.75 ± 0.39 |
| KAN-UNet | não | sim | grid [−1, 1] | 2.79 M | 88.03 ± 0.14 | 86.91 ± 0.18 | 78.82 ± 0.22 |
| W-UNet | sim | não | — | 3.19 M | 88.64 ± 0.19 | 87.64 ± 0.24 | 79.74 ± 0.34 |
| WKAN-UNet | sim | sim | grid [−1, 1] | 3.19 M | 88.31 ± 0.02 | 87.47 ± 0.40 | 79.57 ± 0.62 |
| WKAN-UNet | sim | sim | grid [−1, 1], EMA 0.999 | 3.19 M | 88.45 ± 0.02 | 87.67 ± 0.02 | 79.80 ± 0.08 |
| WKAN-UNet | sim | sim | grid [−1, 1], BN | 3.19 M | 88.68 ± 0.24 | 87.62 ± 0.26 | 79.68 ± 0.30 |
| WKAN-UNet | sim | sim | grid [−1, 1], BN, EMA 0.999 | 3.19 M | 88.54 ± 0.22 | 87.47 ± 0.03 | 79.46 ± 0.11 |
| W-UNet | sim | não | BN, EMA 0.999 | 3.19 M | 88.58 ± 0.33 | 87.57 ± 0.24 | 79.69 ± 0.34 |
| KAN-UNet | não | sim | grid [−2, 2] | 2.79 M | 88.10 ± 0.15 | 86.87 ± 0.26 | 78.77 ± 0.36 |
| WKAN-UNet | sim | sim | grid [−2, 2] | 3.19 M | 88.40 ± 0.12 | 87.42 ± 0.17 | 79.41 ± 0.27 |
| W-UNet | sim | não | atenção no gargalo | 3.71 M | 88.48 ± 0.33 | 87.29 ± 0.40 | 79.35 ± 0.72 |
| WKAN-UNet | sim | sim | grid [−2, 2], atenção no gargalo | 3.72 M | 88.76 ± 0.11 | 87.50 ± 0.40 | 79.47 ± 0.66 |

### run_final — retreino com 2694 imagens, sem validação (modelo final)

| arquitetura | wavelet | KAN | extras | params | test dice | test IoU |
|---|---|---|---|---|---|---|
| W-UNet | sim | não | — | 3.19 M | 88.48 ± 0.16 | 81.00 ± 0.26 |
| W-UNet | sim | não | EMA 0.999 | 3.19 M | 88.28 ± 0.07 | 80.72 ± 0.09 |
| W-UNet | sim | não | BN | 3.19 M | 88.37 ± 0.08 | 80.98 ± 0.23 |
| W-UNet | sim | não | atenção no gargalo | 3.71 M | 87.91 ± 0.09 | 80.37 ± 0.20 |

**Modelo final escolhido:** W-UNet (wavelet, sem KAN), 3,19 M de parâmetros.

## Experimentos preliminares (1 seed, protocolos antigos — só para registro)

| pasta | arquitetura | params | val dice | test dice | test IoU |
|---|---|---|---|---|---|
| runs_v1 | WKAN-UNet | 3.19 M | 85.57 | 84.46 | 76.11 |
| runs500 | WKAN-UNet | 3.19 M | 89.37 | 88.27 | 80.85 |
| runs_v2 | KAN-UNet | 2.79 M | 88.02 | 87.19 | 79.57 |
| runs_v2 | U-Net | 2.79 M | 89.26 | 87.85 | 80.28 |
| runs_v2 | WKAN-UNet | 3.19 M | 89.04 | 88.24 | 81.12 |
| runs_v2 | W-UNet | 3.19 M | 89.38 | 88.41 | 80.99 |

## Onde estão os arquivos

- `experiments/<experimento>/<config>_s<seed>/`: `config.json`, `result.json` e pesos (`best.pt` ou `final.pt`)
- logs de treino: `experiments/run_v3/etapa*.log`, `experiments/run_v4/run_v4*.log`, `experiments/run_final/run_final.log`
- tabela por experimento: `python -m scripts.compare --runs experiments/run_v4`
