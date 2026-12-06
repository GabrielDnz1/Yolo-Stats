# futstats — análise de adversário a partir da transmissão de TV

Etapa 1 (núcleo): planos abertos → detecção YOLO → rastreamento → equipes → campo em metros → posse → passes → Excel por equipe.

## Instalação
```bash
pip install -e ".[ml,dev]"
```

## Modelos (precisa de GPU ou Google Colab)
- Detector (player, goalkeeper, referee, ball): `python scripts/train_detector.py --data <dataset>/data.yaml`
- Pontos do campo (YOLO-pose, keypoints na ordem de `futstats.pitch.PITCH_KEYPOINTS`).

## Uso
```bash
futstats analyze jogo.mp4 --weights detector.pt --pitch-weights campo.pt --home "Casa" --away "Fora" --second-half 3000 --out out/
```
Saída: `out/estatisticas.xlsx` (abas "Equipas" e "Confiança"), `out/frames.parquet`, `out/events.parquet`.

Observação: na v1 a ligação entre o nome informado e a cor da camisa é arbitrária; confira a cor mostrada na coluna `Equipa`.
