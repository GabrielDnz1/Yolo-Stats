# Núcleo do pipeline (vídeo → estatísticas por equipe) — Plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** CLI `futstats analyze jogo.mp4` que filtra planos abertos, detecta e rastreia jogadores e bola, separa as equipes, projeta as posições no campo, calcula posse e passes e exporta as estatísticas por equipe em Excel.

**Architecture:** Pacote Python `futstats/` com um módulo por etapa (cenas, detecção, rastreamento, equipes, campo, posse, eventos, estatísticas). Cada etapa recebe e devolve dataclasses de `futstats/models.py`. Modelos de ML ficam atrás de protocolos simples, para que os testes usem versões falsas.

**Tech Stack:** Python 3.11, ultralytics (YOLO), supervision (ByteTrack), opencv-python, scikit-learn, numpy, pandas, pyarrow, openpyxl, typer, pytest.

**Spec:** `docs/superpowers/specs/2026-12-06-analise-adversario-design.md` (etapas 1 e 2 da "Ordem de construção"). Planos seguintes: identificação de jogadores (etapa 3), eventos, xG e exportação completa (etapa 4), interface web.

## Global Constraints
- Campo padrão: 105 × 68 m, origem no canto superior esquerdo, x ao longo do comprimento.
- Classes do detector: `player`, `goalkeeper`, `referee`, `ball`.
- Só planos abertos entram no pipeline (replays, closes e gráficos são descartados).
- Sem GPU: `--fps` padrão 5 (amostragem); com GPU, o usuário pode usar 25.
- Toda estatística exportada leva uma coluna de confiança: `alta`, `média` ou `estimada`.
- Passe longo: comprimento ≥ 45 m. Direção: frente/trás quando o ângulo com o eixo do gol adversário for ≤ 45°/≥ 135°, lateral entre esses valores.
- Valores ajustados à posse: valor × 50 / % de posse da equipe.

## Review Focus
- Vídeo sem nenhum plano aberto (ou arquivo corrompido): termina com mensagem clara, sem traceback → teste na Task 9.
- Quadros sem homografia (poucos pontos do campo visíveis): posições em metros ficam `None` e as métricas de distância ignoram o quadro → teste na Task 5.
- Bola sumida por muitos quadros: sem posse atribuída, sem passes inventados nesse intervalo → teste na Task 6.
- Árbitro e goleiros com cores parecidas às de uma equipe: excluídos da classificação de equipes pela classe do detector → teste na Task 4.
- Troca de lado no intervalo: direção de ataque recalculada por tempo de jogo → teste na Task 7.

---

### Task 1: Esqueleto do projeto e modelos de dados

**Files:**
- Create: `pyproject.toml`, `futstats/__init__.py`, `futstats/models.py`, `tests/test_models.py`, `.gitignore`

**Interfaces:**
- Produces:
  - `Detection(bbox: tuple[float,float,float,float], cls: str, conf: float)`: xyxy em pixels.
  - `Track(track_id: int, cls: str, bbox, team: int | None = None, pitch_xy: tuple[float,float] | None = None)`
  - `FrameResult(frame_idx: int, t: float, half: int, tracks: list[Track], ball_xy_img: tuple|None, ball_xy_pitch: tuple|None)`
  - `Event(kind: str, t: float, frame_idx: int, team: int, player_track: int|None, start_xy: tuple|None, end_xy: tuple|None, success: bool, attrs: dict)`
  - Helper `Detection.foot_point() -> tuple[float,float]` (centro da base do bbox).

- [ ] **Step 1: Write the failing test**
```python
def test_foot_point_is_bottom_center():
    d = Detection((10, 20, 30, 60), "player", 0.9)
    assert d.foot_point() == (20.0, 60.0)
```
- [ ] **Step 2:** `pytest tests/test_models.py -v` → FAIL (import).
- [ ] **Step 3:** Dataclasses em `futstats/models.py`; `pyproject.toml` com as dependências do Tech Stack e o script `futstats = "futstats.cli:app"`.
- [ ] **Step 4:** `pip install -e .[dev] && pytest -v` → PASS.
- [ ] **Step 5:** `git commit -m "feat: esqueleto e modelos de dados"`

### Task 2: Filtro de planos abertos

**Files:**
- Create: `futstats/scenes.py`, `tests/test_scenes.py`

**Interfaces:**
- Produces:
  - `is_wide_shot(frame: np.ndarray, detections: list[Detection] | None = None) -> bool`
  - `iter_frames(video_path: str, fps: float) -> Iterator[tuple[int, float, np.ndarray]]` → (frame_idx, t_segundos, frame BGR)

Regra: plano aberto ⇔ fração de pixels verdes (HSV H∈[35,85], S≥60, V≥40) ≥ 0,40 **e**, se houver detecções de jogadores, mediana da altura dos bboxes < 12 % da altura do quadro.

- [ ] **Step 1: Write the failing tests**
```python
def test_green_frame_is_wide(): assert is_wide_shot(solid((40,160,40)))
def test_dark_frame_not_wide(): assert not is_wide_shot(solid((20,20,20)))
def test_closeup_players_not_wide():
    dets = [Detection((0,0,50,400),"player",.9)]*3
    assert not is_wide_shot(solid((40,160,40), h=720), dets)
def test_iter_frames_samples_fps(tmp_video_25fps_2s):
    assert len(list(iter_frames(tmp_video_25fps_2s, fps=5))) == 10
```
(`solid` e `tmp_video_25fps_2s` vão em `tests/conftest.py`; o vídeo é gerado com `cv2.VideoWriter`.)
- [ ] **Step 2:** rodar → FAIL.
- [ ] **Step 3:** Implementar com OpenCV; `iter_frames` pula quadros pelo passo `round(fps_video / fps)`.
- [ ] **Step 4:** rodar → PASS.
- [ ] **Step 5:** commit `feat: filtro de planos abertos`

### Task 3: Detector e rastreador

**Files:**
- Create: `futstats/detect.py`, `futstats/track.py`, `scripts/train_detector.py`, `tests/test_track.py`

**Interfaces:**
- Produces:
  - `class Detector: __init__(weights: str, conf: float = 0.3); detect(frame) -> list[Detection]`. Se nenhuma bola for detectada, repete a inferência em 4 recortes sobrepostos (estilo SAHI) só para `ball`.
  - `class Tracker: update(dets: list[Detection]) -> list[Track]` (supervision ByteTrack para pessoas; a bola não é rastreada, é a detecção `ball` de maior confiança).
  - `interpolate_ball(points: list[tuple|None], max_gap: int = 10) -> list[tuple|None]`: interpolação linear só em lacunas ≤ max_gap.
  - `scripts/train_detector.py --data <dataset.yaml> --model yolo11m.pt --epochs 50`: wrapper do `YOLO.train` para um dataset de futebol (ex.: Roboflow football-players-detection).

- [ ] **Step 1: Write the failing tests**
```python
def test_interpolate_fills_short_gap():
    assert interpolate_ball([(0,0),None,(2,2)]) == [(0,0),(1,1),(2,2)]
def test_interpolate_keeps_long_gap():
    pts = [(0,0)] + [None]*11 + [(12,12)]
    assert interpolate_ball(pts, max_gap=10)[5] is None
def test_tracker_keeps_id_for_moving_box():
    t = Tracker(); ids = [t.update([Detection((10+i,10,30+i,60),"player",.9)])[0].track_id for i in range(5)]
    assert len(set(ids)) == 1
```
- [ ] **Step 2:** rodar → FAIL.
- [ ] **Step 3:** Implementar. O `Detector` não é testado com pesos reais (teste marcado `@pytest.mark.slow`, pulado sem `FUTSTATS_WEIGHTS`).
- [ ] **Step 4:** rodar → PASS.
- [ ] **Step 5:** commit `feat: detector, rastreador e interpolação da bola`

### Task 4: Classificação de equipes

**Files:**
- Create: `futstats/teams.py`, `tests/test_teams.py`

**Interfaces:**
- Produces:
  - `class TeamClassifier: fit(crops: list[np.ndarray]) -> None; predict(crop) -> int` (0 ou 1)
  - `assign_teams(frames: list[FrameResult], crops_by_track: dict[int, list[np.ndarray]], clf) -> None`: preenche `Track.team` por voto majoritário da trilha; só para `cls == "player"`. Goleiros recebem a equipe do lado de campo que defendem (Task 7); árbitros ficam `None`.

Cor = histograma HSV (16×4 bins) da metade superior do recorte, com pixels verdes mascarados; KMeans k=2.

- [ ] **Step 1: Write the failing tests**
```python
def test_two_jersey_colors_split():
    clf = TeamClassifier(); clf.fit([crop(RED)]*10 + [crop(BLUE)]*10)
    assert clf.predict(crop(RED)) != clf.predict(crop(BLUE))
def test_referee_gets_no_team(): ...  # Track(cls="referee") permanece team=None após assign_teams
def test_track_majority_vote(): ...    # 7 recortes vermelhos e 3 azuis → equipe do vermelho
```
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5:** commit `feat: classificação de equipes por cor`

### Task 5: Homografia do campo

**Files:**
- Create: `futstats/pitch.py`, `tests/test_pitch.py`

**Interfaces:**
- Produces:
  - `PITCH_KEYPOINTS: dict[str, tuple[float,float]]` (32 pontos em metros: cantos, áreas, círculo central, marcas de pênalti; nomes iguais às classes do modelo de keypoints).
  - `class KeypointModel: __init__(weights); predict(frame) -> dict[str, tuple[float,float]]` (YOLO-pose; pontos com conf < 0,5 descartados).
  - `estimate_homography(img_pts: dict, min_points: int = 4) -> np.ndarray | None` (cv2.findHomography com RANSAC, 3 px; `None` se faltarem pontos ou se o erro de reprojeção mediano for > 1,5 m).
  - `to_pitch(H: np.ndarray | None, pts: list[tuple]) -> list[tuple|None]`: `None` fora de [-5,110]×[-5,73] ou se H for None.

- [ ] **Step 1: Write the failing tests**
```python
def test_roundtrip_known_homography(): ...  # projeta PITCH_KEYPOINTS por H conhecida, estima e confere erro < 0,1 m
def test_too_few_points_returns_none(): assert estimate_homography({"a":(0,0),"b":(1,1),"c":(2,0)}) is None
def test_none_h_gives_none_positions(): assert to_pitch(None, [(1,1)]) == [None]
```
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5:** commit `feat: homografia do campo`

### Task 6: Posse de bola

**Files:**
- Create: `futstats/possession.py`, `tests/test_possession.py`

**Interfaces:**
- Produces: `compute_possession(frames: list[FrameResult], max_dist_m: float = 1.5, min_frames: int = 2, max_ball_gap: int = 10) -> list[tuple[int|None, int|None]]` → (team, track_id) por quadro.

Regras: dono = jogador com equipe mais próximo da bola, se a distância for ≤ max_dist_m. A troca só é confirmada após min_frames consecutivos (histerese). Entre donos, a posse fica com o último dono. Se a bola sumir por mais de max_ball_gap quadros, ou o quadro não tiver homografia, a posse vira (None, None).

- [ ] **Step 1: Write the failing tests**
```python
def test_closest_player_owns_ball(): ...
def test_hysteresis_ignores_single_frame_flip(): ...
def test_ball_missing_long_gap_clears_possession(): ...   # Review Focus
```
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5:** commit `feat: posse de bola`

### Task 7: Direção de ataque e eventos de passe

**Files:**
- Create: `futstats/events.py`, `tests/test_events.py`

**Interfaces:**
- Consumes: `compute_possession` (Task 6).
- Produces:
  - `attack_direction(frames, half: int) -> dict[int, int]` → {team: +1 ou -1} (sentido de x em que a equipe ataca), pela posição média em x dos jogadores de cada equipe naquele tempo (quem fica com média menor ataca para +x).
  - `assign_goalkeeper_teams(frames, directions: dict[int, dict[int,int]]) -> None`: goleiro recebe a equipe que defende o gol do seu lado, por tempo de jogo.
  - `detect_passes(frames, possession) -> list[Event]`: troca de dono na mesma equipe → `Event(kind="pass", success=True)`; troca para a outra equipe → `kind="pass", success=False` mais `kind="interception"` para quem recebeu. `attrs`: `length_m`, `direction` ("forward"/"back"/"lateral"), `long` (length ≥ 45).

- [ ] **Step 1: Write the failing tests**
```python
def test_same_team_change_is_successful_pass(): ...
def test_other_team_change_is_failed_pass_and_interception(): ...
def test_direction_forward_back_lateral(): ...           # ângulos 0°, 180°, 90° com o gol adversário
def test_direction_flips_after_halftime(): ...           # Review Focus
def test_long_pass_threshold_45m(): ...
```
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5:** commit `feat: direção de ataque e passes`

### Task 8: Estatísticas por equipe e exportação

**Files:**
- Create: `futstats/stats.py`, `futstats/export.py`, `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `team_stats(events, possession, team_names: dict[int,str]) -> pd.DataFrame`: uma linha por equipe e colunas com os nomes exatos da lista do usuário: `Equipa`, `Posse, %`, `Passes`, `Passes certos, %`, `Passes para a frente`, `Passes para a frente certos, %`, `Passes para trás`, `Passes para trás certos, %`, `Passes laterais`, `Passes laterais certos, %`, `Passes longos`, `Passes longos certos, %`, `Comprimento médio de passes, m`, `Comprimento médio de passes longos, m`, `Interseções`, `Interceções ajust. à posse`.
  - `confidence_row() -> dict[str,str]`: confiança por coluna (posse, passes e direção = `alta`; comprimentos = `média`; interceptações = `estimada`).
  - `export_xlsx(df, conf, path)`: aba "Equipas" e aba "Confiança".

- [ ] **Step 1: Write the failing tests**
```python
def test_pass_accuracy_percent(): ...         # 8 certos / 10 → 80.0
def test_possession_adjusted_interceptions(): # 10 interceptações, 40 % de posse → 12.5
    ...
def test_export_has_both_sheets(tmp_path): ...
```
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5:** commit `feat: estatísticas por equipe e exportação`

### Task 9: Pipeline e CLI

**Files:**
- Create: `futstats/pipeline.py`, `futstats/cli.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: todas as anteriores.
- Produces:
  - `run(video: str, out_dir: str, fps: float, detector, keypoints, team_names) -> Path`: grava `frames.parquet` (uma linha por track por quadro), `events.parquet` e `estatisticas.xlsx`.
  - CLI: `futstats analyze VIDEO --out DIR --fps 5 --weights W --pitch-weights P --home NOME --away NOME`.
  - Erro amigável `NoWideShotsError` / arquivo ilegível: a CLI imprime `Nenhum plano aberto encontrado no vídeo.` ou `Não foi possível ler o vídeo: <caminho>` e sai com código 2.

- [ ] **Step 1: Write the failing tests**
```python
def test_end_to_end_with_fakes(tmp_path, tmp_video_25fps_2s): ...  # FakeDetector/FakeKeypoints → xlsx existe, 2 linhas
def test_no_wide_shots_exits_cleanly(dark_video): ...              # Review Focus: código 2, mensagem acima
def test_unreadable_video(tmp_path): ...
```
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5: Verificação real (manual):** com pesos treinados, rodar num trecho de 5 min de transmissão: `futstats analyze trecho.mp4 --out out/ --fps 5 ...`. Esperado: xlsx gerado, posse entre 30 % e 70 % e pelo menos 10 passes por equipe a cada 5 min de bola rolando. Registrar os números em `docs/validacao.md`.
- [ ] **Step 6:** commit `feat: pipeline e CLI`
