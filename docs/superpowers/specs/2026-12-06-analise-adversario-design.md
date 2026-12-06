# App de análise de adversário a partir de transmissão de TV — Design

## Intenção
Estudar adversários a partir do vídeo completo da transmissão de TV de um jogo.
O app usa YOLO e visão computacional para detectar, rastrear e gerar eventos e estatísticas automaticamente.
O usuário só cadastra os elencos e confirma quem é cada jogador. O resto é com o app.
A saída segue a lista de colunas no estilo Wyscout (ver "Cobertura das estatísticas").

## Objetivos
- Subir um MP4 de um jogo inteiro (~90–120 min) e receber estatísticas por equipe e por jogador.
- Identificação de jogadores com o mínimo de esforço: o app sugere (cor da camisa e número lido por OCR) e o usuário confirma numa galeria de recortes.
- Visualizações para estudar o adversário: mapa de calor, rede de passes, zonas de perda e recuperação de bola, mapa de chutes, bolas paradas.
- Exportar para Excel/CSV com as colunas da lista do usuário, incluindo os valores /90 e %.
- Cada evento tem link para o momento do vídeo, para conferência.

## Fora do escopo (v1)
- Análise ao vivo.
- Câmera tática ou dados de tracking de terceiros.
- Agregação de várias partidas (fica para a v2; o modelo de dados já guarda partida_id para permitir isso).

## Antiobjetivos
- Números inventados com aparência de precisos: toda estatística estimada leva uma marca de confiança ("alta", "média", "estimada").
- Exigir que o usuário marque evento por evento (isso seria a abordagem C, descartada).

## Restrições
- Câmera de TV em movimento, com zoom, replays, closes e gráficos. Esses trechos precisam ser detectados e excluídos.
- Na TV, metade dos jogadores fica fora da imagem. Eventos fora do quadro se perdem.
- Altura da bola não é observável em 2D. Duelos aéreos e gols de cabeça são inferidos por heurística.
- Custo: ~160 mil quadros por jogo. GPU NVIDIA é fortemente recomendada. Sem GPU: amostrar quadros (ex.: 5 fps) e aceitar algumas horas de processamento.
- Roda localmente no computador do usuário (Python). O Google Colab fica como alternativa para o processamento pesado.

## Abordagens consideradas
- **A. Automático puro**: rápido, mas estatísticas por jogador e eventos de contato ficam ruins.
- **B. Híbrido (escolhida pelo usuário)**: pipeline automático completo, mais uma etapa humana mínima: cadastro do elenco e confirmação de identidade dos jogadores.
- **C. Marcação manual assistida**: precisa, mas trabalhosa, e pouco aproveita o YOLO.
- O usuário escolheu B, com a intervenção humana limitada a cadastrar e identificar jogadores. A revisão de eventos é opcional, não obrigatória.

## Arquitetura (decisões minhas, corrigíveis)
1. **Pré-processamento**: detecção de troca de cena (PySceneDetect) e um classificador de plano (aberto, close, replay ou gráfico). Só os planos abertos seguem no pipeline.
2. **Detecção**: YOLO (Ultralytics, YOLOv8/11) ajustado num dataset público de futebol (ex.: Roboflow football-players), com as classes jogador, goleiro, árbitro e bola. A bola usa inferência em recortes (SAHI) e interpolação temporal.
3. **Rastreamento**: ByteTrack/BoT-SORT para dar IDs por quadro, mais re-identificação (embeddings) para juntar trechos do mesmo jogador entre cortes de câmera.
4. **Equipes**: agrupamento por cor da camisa (embeddings e KMeans) em equipe A, equipe B, árbitro e goleiros.
5. **Calibração do campo**: detecção de pontos-chave do gramado (modelo de keypoints YOLO-pose) e homografia por quadro, para converter pixels em metros num campo de 105×68.
6. **Identificação de jogadores**: OCR do número da camisa (quando legível) por trilha. O usuário confirma numa galeria de recortes agrupados por trilha. As confirmações se propagam pela re-identificação.
7. **Posse e eventos**: posse = jogador mais próximo da bola, com histerese. Eventos derivados por regras sobre as trajetórias:
   - passe (troca de posse na mesma equipe), perda/interceptação (troca entre equipes), chute (bola acelerando em direção ao gol), gol (chute com bola na rede e confirmação pelo placar, via OCR ou recomeço no meio de campo), cruzamento (passe do corredor lateral para a área), drible (portador passa pelo adversário mantendo a posse), duelo (adversários a menos de ~1,5 m disputando a bola), bola parada (bola parada no canto, na marca de pênalti ou em local de falta, seguida de cobrança).
8. **Métricas**: xG por modelo logístico treinado com dados públicos de eventos (StatsBomb open data) a partir de distância, ângulo e tipo. xA = xG do chute que o passe gerou. Minutos jogados vêm da presença da trilha mais as substituições registradas no cadastro.
9. **Interface**: aplicação web local (FastAPI no backend, frontend simples). Telas: cadastro de elenco, upload e progresso, identificação de jogadores, painel do adversário, lista de eventos com vídeo, exportação.
10. **Armazenamento**: SQLite (partidas, jogadores, trilhas, eventos) e Parquet para as posições por quadro.

## Cobertura das estatísticas
- **Cadastro (não vem do vídeo)**: Equipa, Naturalidade, País, Pé, Altura, Peso, Emprestado.
- **Alta confiança**: minutos jogados, passes por equipe e acerto, direção dos passes (frente/trás/lateral), passes recebidos, escanteios, livres, posse.
- **Média**: passes por jogador, comprimento de passe, passes longos, passes para o terço final e para a área, passes progressivos, corridas progressivas, acelerações, toques na área, cruzamentos por flanco, chutes e chutes no alvo, gols, assistências, xG, xA.
- **Estimada (heurística, marcada como tal)**: duelos (gerais, ofensivos, defensivos), desarmes, interceptações, chutes bloqueados, dribles, passes-chave, passes inteligentes, passes em profundidade, segundas e terceiras assistências, defesas e saídas do goleiro, golos sofridos esperados, duelos aéreos, gols de cabeça, faltas.
- **Não suportado na v1**: cartões amarelos e vermelhos (opção de marcação manual com um clique), pênaltis (detectados como bola parada; a conversão depende do gol detectado).
- Valores ajustados à posse seguem a fórmula do Wyscout: valor × 50 / % de posse da equipe.

## Ordem de construção
1. Pipeline de núcleo: cenas → detecção → rastreamento → equipes → homografia, validado num trecho de 5 min.
2. Posse, passes e as métricas de alta confiança, com o painel por equipe.
3. Identificação de jogadores (OCR e galeria) e as estatísticas por jogador.
4. Eventos de média e baixa confiança, xG/xA e exportação completa.

## Deixado para quem constrói
- Escolha exata dos pesos e datasets, limiares das heurísticas, desenho da interface.
- Métrica de validação: comparar com um jogo cujas estatísticas oficiais sejam conhecidas.
