# Resultados — WKAN-UNet para segmentação de lesões de pele (ISIC 2018, Task 1)

Valores em %, média ± desvio padrão entre 3 seeds (0, 1, 2), exceto no run_mlu, que usa 5 (0 a 4). Dice e
IoU são calculados por imagem e depois tirada a média, salvo quando a tabela indica outra forma. Teste = 1000 imagens do teste oficial do ISIC 2018, limiar 0,5.
**Só compare linhas do mesmo experimento**: a divisão de dados ou a receita de treino muda entre eles.

## Configuração comum

Vale para todos os experimentos, com duas exceções: o run_wave_bs32 usa batch 32 e outras wavelets, e o
run_mlu usa a receita do MambaLiteUNet, descrita na seção dele.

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
| run_mlu | 2594 (treino oficial) | 100 (validação oficial) | 1000 | 300 épocas fixas | menor loss de validação / 0,5 |
| run_wave_bs32 | 2594 (treino oficial) | 100 (validação oficial) | 1000 | early stopping, patience 30 | melhor val dice / 0,5 |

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

#### run_v3 — modelos do artigo da WKAN-UNet, métricas somando os pixels do teste

Mesmos checkpoints da etapa 0 acima (divisão original: 2594 treino / 100 validação oficial / 1000 teste
oficial). Aqui as métricas são calculadas como no MambaLiteUNet e em artigos parecidos: TP, FP, FN e TN
são somados sobre todos os pixels das 1000 imagens de teste e só então as métricas são calculadas
(IoU = TP/(TP+FP+FN), DSC = 2TP/(2TP+FP+FN), AC = acurácia, SP = especificidade, SE = sensibilidade).
Nas tabelas acima, ao contrário, o Dice e o IoU são calculados por imagem e depois tirada a média.

| modelo | params | IoU | DSC | AC | SP | SE |
|---|---|---|---|---|---|---|
| U-Net | 2.79 M | 75.61 ± 0.71 | 86.11 ± 0.46 | 92.56 | 96.46 | 82.50 |
| KAN-UNet | 2.79 M | 76.52 ± 0.52 | 86.70 ± 0.33 | 92.78 | 96.15 | 84.12 |
| W-UNet | 3.19 M | 77.76 ± 0.72 | 87.49 ± 0.45 | 93.12 | 95.87 | 86.02 |
| **WKAN-UNet** | 3.19 M | **78.40 ± 1.02** | **87.89 ± 0.64** | **93.29** | 95.67 | **87.16** |

**Leitura:**

- Nesta divisão, a WKAN-UNet fica em primeiro em quase todas as métricas. A ordem dos modelos é parecida
  com a da ablação do artigo original, em que o modelo completo vence. A diferença é que, no artigo, a
  W-UNet ficou em último lugar; aqui, ela fica em segundo, muito perto da WKAN-UNet.
- A wavelet é o efeito mais claro: +0,9 de dice por imagem com ou sem KAN, e +1,2 a +1,9 de IoU somando
  os pixels.
- A vantagem da KAN é pequena e incerta: +0,2 a +0,3 de dice por imagem e +0,6 a +0,9 de IoU somando os
  pixels. Isso fica dentro da variação entre seeds (desvio de até 0,6 a 1,0), e na divisão com validação
  de 400 imagens (run_v4) a KAN não ajudou.
- A validação oficial tem só 100 imagens, então os val dice do run_v3 são bem ruidosos. Isso não afeta o
  teste, que é o mesmo de 1000 imagens em todos os experimentos.
- O artigo original tem mais uma variante na ablação, chamada "KAN". Ele não explica a arquitetura dela,
  e ela não foi implementada aqui.
- Para comparar com a tabela do MambaLiteUNet, use o run_mlu (abaixo), treinado com a receita deles.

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

### run_mlu — modelos do artigo da WKAN-UNet com a receita do MambaLiteUNet

As quatro redes foram retreinadas na divisão oficial, seguindo o código publicado do MambaLiteUNet:

| item | valor |
|---|---|
| pré-processamento | imagem e máscara em 256×256 com interpolação bilinear, máscara binarizada com > 0, entrada dividida por 255 |
| augmentation | rot90 + flip (p = 0,5); rotação de 20° a 79° (p = 0,5) |
| otimizador | AdamW, lr 1e-3, weight decay 1e-2, sem grad clip |
| schedule | cosine annealing com T_max = 50 (lr mínimo 1e-5), 300 épocas |
| batch / perda | 8 / BCE + Dice |
| métricas | somando os pixels de todo o teste, limiar 0,5 |

Três das 20 execuções não convergiram: U-Net seed 4, KAN-UNet seed 0 e WKAN-UNet seed 3. Nelas a menor loss
de validação ficou entre 0,62 e 0,79, contra 0,26 a 0,32 nas outras 17.

**Todas as 5 execuções:**

| modelo | params | IoU | DSC | AC | SP | SE |
|---|---|---|---|---|---|---|
| U-Net | 2.79 M | 71.48 ± 12.50 | 82.81 ± 9.46 | 90.28 ± 5.25 | 93.84 ± 3.44 | 81.49 ± 9.75 |
| KAN-UNet | 2.79 M | 72.97 ± 8.46 | 84.13 ± 6.06 | 91.01 ± 3.30 | 94.27 ± 1.93 | 82.98 ± 6.81 |
| **W-UNet** | 3.19 M | **77.23 ± 1.13** | **87.15 ± 0.72** | **92.79 ± 0.40** | **96.02 ± 0.62** | **84.81 ± 1.47** |
| WKAN-UNet | 3.19 M | 73.92 ± 9.38 | 84.71 ± 6.70 | 91.39 ± 3.72 | 94.83 ± 2.48 | 82.91 ± 6.98 |

**Só as execuções que convergiram** (menor loss de validação abaixo de 0,5; critério definido depois de ver
os resultados, mas que não usa o teste):

| modelo | n | IoU | DSC | AC | SP | SE | dice por imagem |
|---|---|---|---|---|---|---|---|
| U-Net | 4 | 77.05 ± 1.03 | 87.04 ± 0.66 | 92.63 ± 0.40 | 95.37 ± 0.45 | 85.85 ± 0.56 | 87.82 ± 0.34 |
| KAN-UNet | 4 | 76.74 ± 0.70 | 86.84 ± 0.45 | 92.49 ± 0.24 | 95.12 ± 0.39 | 85.99 ± 1.06 | 87.44 ± 0.53 |
| W-UNet | 5 | 77.23 ± 1.13 | 87.15 ± 0.72 | 92.79 ± 0.40 | 96.02 ± 0.62 | 84.81 ± 1.47 | 88.05 ± 0.62 |
| WKAN-UNet | 4 | 78.11 ± 0.28 | 87.71 ± 0.18 | 93.05 ± 0.11 | 95.91 ± 0.60 | 85.99 ± 1.26 | 88.56 ± 0.23 |

**Valores publicados no artigo do MambaLiteUNet** (ISIC 2018, média de 5 execuções):

| modelo | IoU | DSC |
|---|---|---|
| U-Net | 74.64 | 85.48 |
| MambaLiteUNet | 83.60 | 91.07 |

**Leitura:**

- A W-UNet foi a única rede que convergiu nas 5 execuções.
- Entre as execuções que convergiram, as diferenças são pequenas. A WKAN-UNet tem a maior média, mas com uma
  execução a menos que a W-UNet.
- O MambaLiteUNet publica cerca de 5,5 pontos de IoU a mais que o nosso melhor resultado (83,60 contra 78,11).
- A receita e a métrica são as mesmas, mas **os dados não são**. O código deles separa as 2594 imagens do
  treino oficial em 1815 treino / 259 validação / 520 teste, numa ordem que depende da máquina e não foi
  publicada. Aqui são 2594 / 100 / 1000, com o teste oficial. Parte da diferença pode vir daí.

### run_wave_bs32 — família da wavelet (W-UNet, batch 32)

Só a wavelet muda entre as linhas. Todas as redes têm 3,19 M de parâmetros, porque os filtros são fixos.
"Global" soma os pixels de todo o teste.

| wavelet | val dice | test dice | test IoU | IoU global | DSC global |
|---|---|---|---|---|---|
| **db4** | **89.12 ± 0.29** | **88.28 ± 0.28** | **80.93 ± 0.42** | **77.85 ± 0.31** | **87.55 ± 0.20** |
| sym4 | 89.07 ± 0.13 | 87.97 ± 0.09 | 80.69 ± 0.29 | 76.76 ± 0.32 | 86.85 ± 0.20 |
| db2 | 88.77 ± 0.75 | 87.92 ± 0.25 | 80.41 ± 0.33 | 77.43 ± 0.08 | 87.28 ± 0.05 |
| bior4.4 | 88.77 ± 0.11 | 87.74 ± 0.27 | 80.25 ± 0.36 | 76.92 ± 0.54 | 86.95 ± 0.35 |
| haar | 88.95 ± 0.08 | 87.59 ± 0.19 | 80.00 ± 0.30 | 76.69 ± 0.59 | 86.81 ± 0.37 |

**Leitura:**

- A família da wavelet muda pouco: 0,7 de dice entre a melhor e a pior no teste e 0,35 na validação.
- A db4 teve o maior test dice nos 3 seeds, mas isso é só um indício. Na validação ela empata com a sym4.
- Uma rodada com batch 16, interrompida (`run_wave`), apontou o contrário no seed 0: a db4 do run_v3 fez
  87,59 de test dice, e as outras quatro wavelets, de 88,00 a 88,31.
- Dobrar o batch não mudou o resultado da db4: 88,28 com batch 32 e 88,18 com batch 16 (run_v3).
- A db4 foi mantida por ser a do artigo original e ter a maior média na validação.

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
- logs de treino: `experiments/run_v3/etapa*.log`, `experiments/run_v4/run_v4*.log`, `experiments/run_final/run_final.log`,
  `experiments/run_mlu/run_mlu.log`, `experiments/run_wave_bs32/run_wave.log`
- tabela por experimento: `python -m scripts.compare --runs experiments/run_v4`
