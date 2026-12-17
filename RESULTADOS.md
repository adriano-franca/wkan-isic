# Resultados — WKAN-UNet para segmentação de lesões de pele (ISIC 2018, Task 1)

Valores em %, média ± desvio padrão entre 3 seeds (0, 1, 2), exceto no run_mlu, que usa 5 (0 a 4). Dice e
IoU são calculados por imagem e depois tirada a média, salvo quando a tabela indica outra forma. Teste = 1000 imagens do teste oficial do ISIC 2018, limiar 0,5.
**Só compare linhas do mesmo experimento**: a divisão de dados ou a receita de treino muda entre eles.

## Configuração comum

Vale para todos os experimentos, com estas exceções: o run_wave_bs32, o run_color, o run_encoder, o
run_encdwt e as linhas de pirâmide de imagem do run_v3 usam batch 32; o run_wave_bs32 testa outras wavelets;
o run_mlu usa a receita do MambaLiteUNet, descrita na seção dele.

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
| run_color | 2594 (treino oficial) | 100 (validação oficial) | 1000 | early stopping, patience 30 | melhor val dice / 0,5 |
| run_encoder | 2594 (treino oficial) | 100 (validação oficial) | 1000 | early stopping, patience 30 | melhor val dice / 0,5 |
| run_encdwt | 2594 (treino oficial) | 100 (validação oficial) | 1000 | early stopping, patience 30 | melhor val dice / 0,5 |

O `result.json` também guarda o test dice com o limiar escolhido na validação (`test_dice_thr`), mas as
tabelas usam sempre o limiar 0,5.

## Resumo de todos os experimentos

Teste oficial (1000 imagens), média ± desvio entre 3 seeds, limiar 0,5. "IoU global" soma os pixels de todo
o teste (métrica do MambaLiteUNet). Em negrito, o melhor test dice de cada bloco.

**Redes:**

- **U-Net:** encoder e decoder convolucionais; desce com average pooling e sobe com convolução transposta.
- **KAN-UNet:** U-Net com blocos KAN (B-spline) nos 2 níveis mais profundos.
- **W-UNet:** U-Net em que os 2 níveis mais profundos descem com DWT db4 e a 1ª subida usa IWT. Os blocos são
  MLP, com o mesmo número de parâmetros dos blocos KAN.
- **WKAN-UNet:** a rede do artigo, com DWT, IWT e blocos KAN.
- **R18:** os níveis H/2 a H/16 do encoder são trocados por uma ResNet-18 até o layer3.

| experimento | rede | descrição | params | val dice | test dice | test IoU | IoU global |
|---|---|---|---|---|---|---|---|
| **run_v3**: validação oficial (100), batch 16 | U-Net | baseline convolucional | 2,79 M | 88,62 ± 0,06 | 87,31 ± 0,34 | 79,86 ± 0,40 | 75,61 |
| | KAN-UNet | KAN no grid [−1, 1] | 2,79 M | 88,05 ± 0,41 | 87,54 ± 0,21 | 79,99 ± 0,18 | 76,52 |
| | W-UNet | DWT + IWT, blocos MLP | 3,19 M | 89,22 ± 0,46 | 88,18 ± 0,52 | 80,85 ± 0,79 | 77,76 |
| | **WKAN-UNet** | **rede do artigo** | 3,19 M | 89,31 ± 0,39 | **88,47 ± 0,61** | **81,16 ± 0,78** | **78,40** |
| | KAN-UNet | grid da KAN em [−2, 2] | 2,79 M | 88,11 ± 0,56 | 86,77 ± 0,75 | 78,96 ± 1,12 | — |
| | WKAN-UNet | grid da KAN em [−2, 2] | 3,19 M | 89,52 ± 0,13 | 88,35 ± 0,39 | 80,80 ± 0,63 | — |
| | W-UNet | + self-attention no gargalo | 3,71 M | 88,90 ± 0,53 | 87,88 ± 0,35 | 80,54 ± 0,53 | — |
| | WKAN-UNet | grid [−2, 2] + attention no gargalo | 3,72 M | 89,87 ± 0,10 | 87,83 ± 0,17 | 80,19 ± 0,41 | — |
| | W-UNet | + pirâmide de imagem (imagem reduzida somada após cada DWT), batch 32 | 3,19 M | 89,43 ± 0,26 | 88,00 ± 0,29 | 80,67 ± 0,49 | — |
| | WKAN-UNet | + pirâmide de imagem, batch 32 | 3,19 M | 89,20 ± 0,16 | 88,09 ± 0,24 | 80,63 ± 0,41 | — |
| **run_v4**: validação de 400 tiradas do treino, batch 16 | U-Net | baseline | 2,79 M | 87,99 ± 0,06 | 86,79 ± 0,33 | 78,75 ± 0,39 | — |
| | KAN-UNet | grid [−1, 1] | 2,79 M | 88,03 ± 0,14 | 86,91 ± 0,18 | 78,82 ± 0,22 | — |
| | KAN-UNet | grid [−2, 2] | 2,79 M | 88,10 ± 0,15 | 86,87 ± 0,26 | 78,77 ± 0,36 | — |
| | W-UNet | DWT + IWT | 3,19 M | 88,64 ± 0,19 | 87,64 ± 0,24 | 79,74 ± 0,34 | — |
| | W-UNet | + BatchNorm + EMA dos pesos | 3,19 M | 88,58 ± 0,33 | 87,57 ± 0,24 | 79,69 ± 0,34 | — |
| | W-UNet | + attention no gargalo | 3,71 M | 88,48 ± 0,33 | 87,29 ± 0,40 | 79,35 ± 0,72 | — |
| | **W-UNet** | **+ CGA nos skips** (portões cruzados do MambaLiteUNet, sem Mamba) | 3,43 M | 88,52 ± 0,14 | **87,83 ± 0,29** | **80,12 ± 0,38** | — |
| | WKAN-UNet | rede do artigo | 3,19 M | 88,31 ± 0,02 | 87,47 ± 0,40 | 79,57 ± 0,62 | — |
| | WKAN-UNet | + EMA | 3,19 M | 88,45 ± 0,02 | 87,67 ± 0,02 | 79,80 ± 0,08 | — |
| | WKAN-UNet | + BatchNorm | 3,19 M | 88,68 ± 0,24 | 87,62 ± 0,26 | 79,68 ± 0,30 | — |
| | WKAN-UNet | + BatchNorm + EMA | 3,19 M | 88,54 ± 0,22 | 87,47 ± 0,03 | 79,46 ± 0,11 | — |
| | WKAN-UNet | grid [−2, 2] | 3,19 M | 88,40 ± 0,12 | 87,42 ± 0,17 | 79,41 ± 0,27 | — |
| | WKAN-UNet | grid [−2, 2] + attention | 3,72 M | 88,76 ± 0,11 | 87,50 ± 0,40 | 79,47 ± 0,66 | — |
| **run_final**: 2694 imagens de treino, sem validação, 150 épocas, batch 16 | **W-UNet** | **DWT + IWT** | 3,19 M | — | **88,48 ± 0,16** | **81,00 ± 0,26** | — |
| | W-UNet | + EMA | 3,19 M | — | 88,28 ± 0,07 | 80,72 ± 0,09 | — |
| | W-UNet | + BatchNorm | 3,19 M | — | 88,37 ± 0,08 | 80,98 ± 0,23 | — |
| | W-UNet | + attention no gargalo | 3,71 M | — | 87,91 ± 0,09 | 80,37 ± 0,20 | — |
| **run_wave_bs32**: validação oficial, batch 32 | **W-UNet** | **wavelet db4** | 3,19 M | 89,12 ± 0,29 | **88,28 ± 0,28** | **80,93 ± 0,42** | **77,85** |
| | W-UNet | wavelet sym4 | 3,19 M | 89,07 ± 0,13 | 87,97 ± 0,09 | 80,69 ± 0,29 | 76,76 |
| | W-UNet | wavelet db2 | 3,19 M | 88,77 ± 0,75 | 87,92 ± 0,25 | 80,41 ± 0,33 | 77,43 |
| | W-UNet | wavelet bior4.4 | 3,19 M | 88,77 ± 0,11 | 87,74 ± 0,27 | 80,25 ± 0,36 | 76,92 |
| | W-UNet | wavelet haar | 3,19 M | 88,95 ± 0,08 | 87,59 ± 0,19 | 80,00 ± 0,30 | 76,69 |
| **run_color**: validação oficial, batch 32 | W-UNet | db4 + augmentation de cor forte | 3,19 M | 88,81 ± 0,25 | 88,38 ± 0,29 | 81,21 ± 0,42 | — |
| **run_encoder**: validação oficial, batch 32 | **R18 + IWT** | **ResNet-18 pré-treinada (ImageNet) + IWT na 1ª subida** | 3,72 M | 90,22 ± 0,32 | **89,09 ± 0,06** | **81,91 ± 0,14** | **80,15** |
| | R18 sem wavelet | ResNet-18 pré-treinada, decoder só com convolução transposta | 3,33 M | 89,95 ± 0,45 | 88,85 ± 0,13 | 81,51 ± 0,28 | 79,87 |
| | R18 sem pré-treino | ResNet-18 com pesos aleatórios + IWT | 3,72 M | 90,01 ± 0,09 | 88,56 ± 0,36 | 81,46 ± 0,70 | 78,56 |
| **run_encdwt**: validação oficial, batch 32 | R18 + DWT + IWT | ResNet-18 pré-treinada + DWT somada às 4 descidas + IWT nas 4 subidas | 3,99 M | 90,16 ± 0,22 | 88,52 ± 0,01 | 80,93 ± 0,04 | 79,54 |

**Sem treinar (TTA = média das 8 rotações/espelhamentos; ensemble = média das probabilidades dos 3 seeds):**

| base | TTA / ensemble | test dice | IoU global | DSC global |
|---|---|---|---|---|
| W-UNet db4 (run_wave_bs32) | ensemble + TTA | 88,86 | 79,09 | 88,33 |
| R18 + IWT | 1 rede + TTA (média dos 3 seeds) | 89,66 | 81,01 | — |
| R18 + IWT | ensemble | 89,74 | 81,20 | — |
| **R18 + IWT** | **ensemble + TTA** | **90,02** | **81,58** | **89,87** |
| as 15 redes do run_encoder, run_encdwt e run_wave_bs32 (db4) | ensemble + TTA | 89,93 | 81,42 | — |

O protocolo do MambaLiteUNet (run_mlu) só usa métricas globais e está na seção dele.

**Cuidados ao comparar:**

- O run_v4 valida em 400 imagens tiradas do treino, então treina com menos dados e tem números mais baixos. O
  run_final não tem validação.
- Linhas com batch 16 e com batch 32 não são diretamente comparáveis. A comparação justa da melhor rede é
  contra a W-UNet db4 do run_wave_bs32 (mesmo protocolo): 89,09 contra 88,28.
- Melhor rede única até agora: **R18 + IWT**. Melhor resultado geral: seu ensemble de 3 seeds com TTA.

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
| W-UNet | sim | não | pirâmide de imagem, batch 32 | 3.19 M | 89.43 ± 0.26 | 88.00 ± 0.29 | 80.67 ± 0.49 |
| WKAN-UNet | sim | sim | grid [−1, 1], pirâmide de imagem, batch 32 | 3.19 M | 89.20 ± 0.16 | 88.09 ± 0.24 | 80.63 ± 0.41 |

As linhas de pirâmide de imagem (ideia do DAW-Mamba: a imagem reduzida à resolução de cada nível é
concatenada às sub-bandas logo após cada DWT) foram treinadas na branch `img-pyramid`, com batch 32. A W-UNet
com pirâmide perdeu no teste nos 3 seeds para a W-UNet db4 do run_wave_bs32 (88,00 contra 88,28), e a
WKAN-UNet com pirâmide ficou abaixo da versão sem pirâmide (88,09 contra 88,47). Descartada.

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
| W-UNet | sim | não | CGA nos skips H/8, H/4, H/2 | 3.43 M | 88.52 ± 0.14 | 87.83 ± 0.29 | 80.12 ± 0.38 |

CGA = Cross-Gated Attention do MambaLiteUNet, sem o bloco Mamba (trocado por um MLP por pixel). Ficou +0,19
de test dice acima da W-UNet sem CGA, mas abaixo dela na validação (88,52 contra 88,64): sem ganho confiável.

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

### run_color — augmentation de cor forte (W-UNet db4, batch 32)

| configuração | val dice | test dice | test IoU |
|---|---|---|---|
| W-UNet db4 (run_wave_bs32) | 89.12 ± 0.29 | 88.28 ± 0.28 | 80.93 ± 0.42 |
| + cor forte (`--strong-color`) | 88.81 ± 0.25 | 88.38 ± 0.29 | 81.21 ± 0.42 |

+0,10 no teste e −0,31 na validação: sem ganho.

### run_encoder — encoder ResNet-18 (batch 32)

A ResNet-18 (conv1 até layer3) substitui enc2, enc3, down1 e down2. Ela devolve os mapas em H/2 (64 canais),
H/4 (64), H/8 (128) e H/16 (256). O enc1 em resolução cheia e o decoder continuam iguais. Pré-treino:
ImageNet (torchvision IMAGENET1K_V1). Flags: `--encoder resnet18`, `--no-pretrained`.

| rede | params | val dice | test dice | test IoU | IoU global | DSC global | AC | SP | SE |
|---|---|---|---|---|---|---|---|---|---|
| W-UNet db4 (referência, run_wave_bs32) | 3.19 M | 89.12 ± 0.29 | 88.28 ± 0.28 | 80.93 ± 0.42 | 77.85 ± 0.31 | 87.55 ± 0.20 | 93.14 | 95.84 | 86.19 |
| **R18 pré-treinada + IWT** | 3.72 M | **90.22 ± 0.32** | **89.09 ± 0.06** | **81.91 ± 0.14** | **80.15 ± 0.18** | **88.98 ± 0.11** | **93.85** | 95.80 | 88.83 |
| R18 sem pré-treino + IWT | 3.72 M | 90.01 ± 0.09 | 88.56 ± 0.36 | 81.46 ± 0.70 | 78.56 ± 0.27 | 87.99 ± 0.17 | 93.38 | 95.98 | 86.69 |
| R18 pré-treinada, sem wavelet | 3.33 M | 89.95 ± 0.45 | 88.85 ± 0.13 | 81.51 ± 0.28 | 79.87 ± 0.24 | 88.81 ± 0.15 | 93.75 | 95.70 | 88.71 |

**Leitura:**

- A R18 pré-treinada + IWT ganha da referência por +0,81 de test dice e +2,3 de IoU global, à frente nos 3
  seeds na validação e no teste. É a melhor rede única até agora.
- A maior parte do ganho vem do pré-treino: +0,53 de test dice e +1,6 de IoU global sobre a mesma rede sem
  pré-treino (à frente nos 3 seeds no teste; na validação a diferença é só +0,21).
- A ResNet sem pré-treino ainda ganha +0,28 de test dice da referência.
- A IWT no decoder dá +0,24 de test dice, à frente nos 3 seeds no teste, mas dividida na validação e com
  0,39 M de parâmetros a mais: indício fraco.

### run_encdwt — DWT na ResNet-18 e IWT em todo o decoder (batch 32)

Ramo paralelo em cada uma das 4 descidas da ResNet (conv1, maxpool, layer2, layer3): DWT db4 → sub-bandas
LH, HL, HH → conv 1×1, somado à saída da descida. A conv 1×1 começa em zero, então o treino parte da ResNet
pré-treinada intacta. No decoder, as subidas dec3, dec2 e dec1 também passam a usar IWT. Flags: `--enc-dwt`,
`--dec-iwt`.

| rede | params | val dice | test dice | test IoU | IoU global | DSC global | AC | SP | SE |
|---|---|---|---|---|---|---|---|---|---|
| **R18 pré-treinada + IWT** (run_encoder) | 3.72 M | **90.22 ± 0.32** | **89.09 ± 0.06** | **81.91 ± 0.14** | **80.15 ± 0.18** | **88.98 ± 0.11** | **93.85** | **95.80** | 88.83 |
| R18 + DWT + IWT nas 4 subidas | 3.99 M | 90.16 ± 0.22 | 88.52 ± 0.01 | 80.93 ± 0.04 | 79.54 ± 0.12 | 88.61 ± 0.08 | 93.51 | 94.77 | 90.27 |

**Leitura:** empate na validação e −0,57 de test dice, atrás nos 3 seeds. A rede marca mais pele como lesão
(área marcada a mais = 23,7% da lesão, contra 19,0%) e o contorno piora (HD95 mediana de 10,6 px contra 9,4).
Descartada. Não foi testado qual das duas mudanças (DWT ou IWT) causou a piora.

### TTA e ensemble (sem treinar)

Probabilidades médias das 8 transformações diedrais (TTA) e/ou dos 3 seeds (ensemble), limiar 0,5. Detalhes
em `experiments/analysis_exps/summary.txt` (`python -m scripts.analyze_exps --tta`).

| base | configuração | test dice | IoU global | DSC global |
|---|---|---|---|---|
| R18 + IWT | 1 rede (média dos 3 seeds) | 89.09 | 80.15 | 88.98 |
| R18 + IWT | 1 rede + TTA | 89.66 | 81.01 | — |
| R18 + IWT | ensemble de 2 seeds + TTA | 89.93 | 81.46 | — |
| R18 + IWT | ensemble de 3 seeds | 89.74 | 81.20 | — |
| **R18 + IWT** | **ensemble de 3 seeds + TTA** | **90.02** | **81.58** | **89.87** |
| 3 ResNets pré-treinadas diferentes, 1 seed cada | ensemble + TTA | 89.67 | 81.22 | — |
| 5 arquiteturas, 1 seed cada | ensemble + TTA | 89.86 | 81.28 | — |
| 15 redes (5 arquiteturas × 3 seeds) | ensemble + TTA | 89.93 | 81.42 | — |
| W-UNet db4 | ensemble de 3 seeds + TTA | 88.86 | 79.09 | 88.33 |

**Leitura:**

- TTA + ensemble somam +0,93 de test dice e +1,4 de IoU global à R18 + IWT, sem treinar nada.
- Ensemble de arquiteturas diferentes não ganha do ensemble de seeds da melhor rede: as variantes de ResNet
  discordam em 2,2–2,5% dos pixels, quase o mesmo que dois seeds da mesma rede (2,3%, com TTA).
- O ganho por seed cai rápido (1 → 2 → 3 seeds: 89,66 → 89,93 → 90,01, com TTA). Mais seeds servem mais
  para comparações confiáveis do que para subir o resultado.
- Limiar 0,6 (escolhido na validação) dá 90,09 de test dice, mas baixa o IoU global para 81,21. Para comparar
  com o MambaLiteUNet, vale o 0,5.
- Pós-processamento (manter o maior componente e preencher buracos) rende no máximo +0,06.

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
  `experiments/run_mlu/run_mlu.log`, `experiments/run_wave_bs32/run_wave.log`, `experiments/run_color/run_color.log`,
  `experiments/run_encoder/run_encoder.log`, `experiments/run_encdwt/run_encdwt.log`
- análise de erros dos últimos experimentos: `experiments/analysis_exps/` (`python -m scripts.analyze_exps --tta`)
- tabela por experimento: `python -m scripts.compare --runs experiments/run_v4`
