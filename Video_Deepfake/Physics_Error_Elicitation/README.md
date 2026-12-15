# 물리 오류 유도 비디오 합성 파이프라인 (2차년도, 2026)

> 안티-딥페이크 과제 2차년도 KAIST 수행 내용 중 **물리 오류 유도 이미지·비디오 합성 데이터 생성 기술**의 코드입니다.
> 실제 비디오의 첫 프레임과 캡션에서 출발해 오류 유도용 프롬프트(T_a)를 쓰고, 이미지·텍스트 기반 비디오 생성(I2V)
> 모델로 비디오를 만든 뒤, VLM 판정으로 오류 여부와 오류 범주 레이블을 붙입니다.

## 연차보고서 항목과 코드

수치는 2026년 연차보고서(KAIST 작성분)에 적은 값입니다.

| 연차보고서 항목 | 결과 | 코드 |
|---|---|---|
| 합성 비디오 생성 (Physion-Eval 장면) | Wan2.2·LTX-2·MAGI-1로 320편 생성 (Wan2.2 140, LTX-2 140, MAGI-1 40) | `analysis/task_pilot/overnight.py`, `worker_wan.py`, `worker_ltx.py`, `magi/worker_magi.py` |
| 다양한 텍스트로 구성된 데이터셋 설계 | WISA-80K 소스 2,400개, T_a 작성 2,916회 중 규칙 준수 검사 통과 2,355개 | `analysis/task_wisa/make_jobs.py`, `draft_ta.py`, `analysis/task_pilot/attacker.py`, `prompts/` |
| 오류 범주 정의와 레이블 형식 | 6개 범주(물체 영속성, 형태·부피 보존, 힘·운동, 고체성, 인과, 접촉)와 우선순위 | `analysis/task_pilot/common.py` (`CATEGORIES`), `prompts/judge_vlm_v1.txt` |
| 수동 레이블링 | Physion-Eval 소스 비디오 320편 전량 레이블링, 사람이 오류로 표시한 비디오 88편 | `analysis/task_pilot/label/`, `analysis/task_loop/review.py` |
| VLM 판정 모델 선정 | 공개 사람 레이블 비디오 120편, VLM 3종 × 입력 방식 2종 비교, gemini-4-argon(비디오 직접 입력, AUC 0.729) 선정 | `analysis/vlm_judge_screen/` |
| 판정 정확도 확인 | 사람 레이블과 VLM 판정 비교, 일치율 83% (AUC 0.83) | `analysis/task_pilot/analyze.py calibrate`, `judge/` |
| 오류 레이블링 자동화 | 합성 비디오 2,355편 자동 판정, 오류 1,037편 · 정상 1,316편 | `analysis/task_wisa/judge.py` |
| 강화학습 방식의 반복 생성 | 첫 회차 168편 생성. 판정이 나온 78편에서 오류 판정 비율 T_0 44%(11/25) → T_a 58%(31/53) (예비 결과) | `analysis/task_loop/` |
| 대규모 생성과 FVD | 오류 유도 비디오 1,089편 FVD 328.0 (WISA-80K 실제 비디오 2,048편 기준) | `analysis/task_wisa/fvd.py`, `analysis/task_comparison/wisa_floor.py` |

FVD 328.0은 WISA 소스 오류 판정 비디오 1,035편과, Physion-Eval 소스에서 T_a로 만들고 사람이 오류로 확인한 3종 모델
비디오 54편을 합친 1,089편의 값입니다. `task_wisa/fvd.py compute ... flagged`는 이 중 WISA 소스 1,035편만 계산하며
(FVD 335.2), 두 집합을 합쳐 계산하는 단계는 이 레포에 별도 스크립트로 들어 있지 않습니다.

## 파이프라인

1. **소스 준비**: 실제 비디오의 첫 프레임(1280×720)과 공개 캡션(T_0)을 소스로 씁니다.
   Physion-Eval 소스는 `split.py`가 범주별 오류 유도 용이성 점수를 매기고 집합을 나눕니다.
   WISA-80K 소스는 `task_wisa/make_jobs.py`가 FVD 기준 집합과 겹치지 않는 클립을 고릅니다.
2. **오류 유도용 프롬프트(T_a) 작성**: 오류 유도용 LLM(claude-opus-5-5)이 첫 프레임, T_0, 목표 오류 범주를 받아
   T_a를 씁니다(`task_pilot/attacker.py`). 오류를 직접 지시하는 T_a는 금지어 사전(`leak_dictionary_v1.json`)과
   별도 LLM(gemini-3.8-flash) 점검(`leakcheck_v1.txt`)으로 걸러 내고, 걸린 T_a는 다시 씁니다.
3. **비디오 생성**: 같은 첫 프레임과 T_0 또는 T_a로 I2V 모델이 24fps, 약 5초(120~121프레임) 비디오를 만듭니다.
   생성기는 작업 파일(JSON 목록)을 받아 동작하고, `.claim` 파일로 여러 GPU·서버가 같은 비디오를 중복 생성하지
   않게 합니다(`task_pilot/worker_common.py`).
4. **오류 판정**: VLM 판정(gemini-4-argon, `prompts/judge_vlm_v1.txt`)이 비디오마다 오류 여부, 0~10점 점수, 범주,
   오류 구간을 냅니다. Physion-Eval 경로와 반복 생성 경로에서는 품질 검사(layer 0)와 SAM 3 물체 추적(layer 2)
   점수를 VLM 점수와 로지스틱 회귀로 결합해 오류 확률 S_e를 계산합니다(`task_pilot/judge/`, `calibrate.json`).
   WISA 대규모 경로는 시간 제약으로 layer 0과 layer 2를 건너뛰고 VLM 점수 7점 이상을 오류로 판정합니다
   (`task_wisa/judge.py` 첫머리에 이유를 적어 두었습니다).
5. **반복 생성(오류 유도 전략 갱신)**: 생성 모델 가중치는 고정하고, judge 판정을 보상으로 삼아 오류 유도 전략
   저장소를 갱신합니다. 상태는 첫 프레임과 목표 범주, 행동은 T_a, 보상은 judge의 오류 판정입니다
   (`task_loop/summariser.py`, `attacker_v2.py`, `reward.py`).
6. **FVD**: I3D 특징으로 WISA-80K 실제 비디오 2,048편과의 FVD를 계산합니다(`task_comparison/wisa_floor.py`의 규약).

## 폴더 구성

원래 연구 레포의 `analysis/` 구조를 그대로 옮겼습니다. 코드가 서로의 위치를 상대 경로로 찾기 때문입니다.
이 폴더(`Physics_Error_Elicitation/`)가 원래 레포의 루트 역할을 합니다.

```
Physics_Error_Elicitation/
├── analysis/
│   ├── task_pilot/        # Physion-Eval 소스 파일럿: 소스 분할, T_a 작성, 생성 워커, 판정, 레이블링, 분석
│   │   ├── prompts/       # 동결된 프롬프트와 금지어 사전 (수정하지 않은 원본)
│   │   ├── judge/         # layer 0 품질 검사, layer 2 물체 추적, VLM 판정, S_e 결합
│   │   ├── label/         # 사람 레이블링 화면 (Jupyter, ipywidgets)
│   │   └── magi/          # MAGI-1 워커와 설정
│   ├── task_loop/         # 반복 생성: 소스 추첨, attacker v2, 전략 요약, 생성, 판정, 리뷰, 보상
│   ├── task_wisa/         # WISA-80K 소스 대규모 생성, 자동 판정, FVD
│   ├── vlm_judge_screen/  # VLM 판정 모델 후보 비교
│   ├── task_comparison/   # 생성 설정 상수, LoRA 병합, 클립별 시드, FVD 측정 규약
│   ├── task_indistribution/  # I3D 특징 추출, Fréchet distance
│   └── judge_layer_pilot/    # layer 0·layer 2 보조 모듈
└── README.md
```

## 준비

### 외부 모델

| 모델 | 받는 곳 | 지정 방법 |
|---|---|---|
| Wan2.2 I2V-A14B | Hugging Face `Wan-AI/Wan2.2-I2V-A14B-Diffusers` (2차년도 생성은 snapshot `596658fd9ca6b7b71d5057529bbf319ecbc61d74`) | 환경변수 `WAN22_MODEL` |
| Wan2.2 4-step distill LoRA | Hugging Face `lightx2v/Wan2.2-Distill-Loras`의 high/low noise rank64 1022 파일 두 개 | `analysis/task_comparison/weights/wan22_distill_lora/` 또는 `WAN_DISTILL_LORA_DIR` |
| LTX-2 | Hugging Face `Lightricks/LTX-2` (distilled LoRA와 latent upsampler 포함) | 환경변수 `LTX2_MODEL` |
| MAGI-1 24B | 코드는 아래 참고, 가중치는 MAGI-1 공개 가중치(24B base, T5, VAE) | 코드는 이 폴더 아래 `MAGI-1/`, 가중치는 `downloads/` (`magi/config_f96.json`의 `./downloads/...` 경로) |
| I3D (FVD) | StyleGAN-V의 `i3d_torchscript.pt`. 처음 실행할 때 `~/.cache/torch/hub/checkpoints/`로 자동 다운로드 | — |
| SAM 3, pyiqa 등 | 판정 코드가 Hugging Face·pip에서 받음 | — |

생성 워커는 `HF_HUB_OFFLINE=1`을 기본값으로 둡니다. 워커를 직접 실행할 때는 처음 한 번 `HF_HUB_OFFLINE=0`으로 받을 수
있지만, `overnight.py`와 `task_loop/generate.py`는 워커 환경에 `HF_HUB_OFFLINE=1`을 강제하므로 가중치를 미리 내려받아
두어야 합니다.

MAGI-1 워커(`magi/worker_magi.py`)는 `inference.pipeline.pipeline_w_guidance.MagiPipeline`을 씁니다. 이 파일은 원본
MAGI-1에는 없고 공개 포크 [YuanJianhao508/MAGI-1](https://github.com/YuanJianhao508/MAGI-1)(main, `5fb4130`)에 있습니다.
2차년도 비디오는 이 포크에 로컬 수정을 더한 트리로 생성했고, 그 수정분은 공개하지 않았습니다. 원 포크로 생성하면
결과가 다를 수 있습니다. 워커는 guidance를 끈 일반 생성만 하는데, guidance를 끄는 스위치(`enable_guidance`)도 이
로컬 수정분에 있습니다. 수정하지 않은 포크에서는 V-JEPA 모델을 내려받아 불러오고, guidance 계산을 세기 0으로
수행하므로 더 느리고 GPU 메모리도 더 씁니다.

### 데이터

| 데이터 | 위치 | 형식 |
|---|---|---|
| Physion-Eval 소스 | `data_share/physion_eval_gen_request_2026-09-28/` | `prompts.csv` (`source_id,image,prompt`)와 `images/<source_id>.jpg` |
| Physion-Eval 비디오 (판정 모델 선정용) | `physion-eval/videos/` 또는 `PHYSION_EVAL_VIDEOS` | Physion-Eval 공개 비디오 |
| WISA-80K | `WISA-80K/data/wisa-80k.json`, `WISA-80K/videos_extracted/` | WISA-80K 공개 데이터 |

이 레포에는 생성된 T_a, 판정 결과, 사람 레이블, 비디오, 소스 분할 결과를 넣지 않았습니다. 예외로, 판정에 필요한
동결 값 세 파일(`task_pilot/calibrate.json`의 S_e 계수와 임계값, `task_pilot/alpha_cal.json`,
`task_pilot/judge/layer0_thresholds.json`)은 넣었습니다. 그래서 다음 두 단계는
여기 있는 파일만으로는 그대로 재현되지 않습니다.

- `task_pilot/split.py`는 판정 도구 개발에 이미 쓴 소스를 빼기 위해 공개하지 않은 ID 목록 세 개
  (`judge_layer_pilot/set_sub.json`, `task_comparison/scenes80.json`, `vlm_judge_screen/set.json`)를 읽습니다.
- `vlm_judge_screen/build_set.py`는 GeoPhys 재검증 코드와 사람이 확인한 오류 시각 목록이 필요합니다
  (`GEOPHYS_REVAL_DIR`).

### LLM·VLM 호출

LLM·VLM은 OpenAI 호환 gateway로 호출합니다.

- `LETSUR_API_KEY`: API 키. 환경변수가 없으면 이 폴더의 `.env`에서 `LETSUR_API_KEY=` 줄을 읽습니다.
  `.env`는 커밋하지 마세요.
- `LETSUR_BASE_URL`: gateway 주소. 기본값 `https://gw.letsur.ai/v1`.

모든 호출은 단계별 비용 기록 파일(`gateway_ledger.jsonl`)에 남고, 정해 둔 상한(`common.GATEWAY_CAP`)을 넘으면
멈춥니다.

### 파이썬 환경

생성 모델마다 의존성이 달라 환경을 나눠 씁니다. 각 파일 첫머리의 usage에 어느 환경인지 적어 두었습니다.

- Wan2.2·LTX-2 워커: 각각 diffusers 환경. `overnight.py`는 `PY_WAN`, `PY_LTX`로 인터프리터를 받습니다(절대 경로로 지정).
- MAGI-1 워커: MAGI-1 환경과 `torchrun` (`TORCHRUN`, 절대 경로로 지정).
- T_a 작성·판정·분석 (`deepfake` 환경): `openai`, `numpy`, `opencv-python`, `scikit-learn`.
- layer 0·layer 2 (`judge` 환경): `torch`, `transformers`(SAM 3), `pyiqa`, `scenedetect`.
- FVD (`vg` 환경): `torch`, `decord`.
- 레이블링 화면: `ipywidgets`, `anywidget`.
- ffmpeg 경로는 `FFMPEG`로 바꿀 수 있습니다(기본 `ffmpeg`).

## 실행 순서

### WISA-80K 대규모 생성 (`analysis/task_wisa/`)

```bash
cd analysis/task_wisa
python make_jobs.py <N> ltx2                  # 소스 N개 선택, 첫 프레임 추출 -> frames/, jobs_ltx2.json
python draft_ta.py draft <N>                  # T_a 작성과 규칙 준수 검사 -> ta_attempts.jsonl
python draft_ta.py jobs <N>                   # 통과한 T_a로 작업 파일 작성 -> jobs_ltx2_ta.json
cd ../task_pilot                              # 생성: GPU마다 워커 하나 (WORKER_SHARD=i/K)
CUDA_VISIBLE_DEVICES=0 WORKER_SHARD=0/1 MANIFEST_DIR=../task_wisa/manifest \
  python worker_ltx.py ../task_wisa/jobs_ltx2_ta.json
cd ../task_wisa
python judge.py vlm jobs_ltx2_ta.json         # VLM 판정 -> vlm.jsonl
python judge.py score jobs_ltx2_ta.json       # 오류 판정 -> judge_ltx2_ta.jsonl
python fvd.py extract jobs_ltx2_ta.json cuda  # I3D 특징
python fvd.py compute jobs_ltx2_ta.json flagged
```

FVD 기준 집합의 특징은 먼저 `python analysis/task_comparison/wisa_floor.py --extract`로 만들어 둡니다.

### Physion-Eval 파일럿 (`analysis/task_pilot/`)

1. `split.py fitness` → `draw` → `verify`: 오류 유도 용이성 점수와 소스 집합 분할
2. `attacker.py`: T_a 작성과 규칙 준수 검사
3. `overnight.py`: T_0 생성 (`PILOT_COND=ta`이면 T_a 생성). 빈 GPU를 기다렸다가 워커를 띄웁니다.
4. `judge/run_layer0.py`, `judge/objects.py`, `judge/run_layer2.py`, `judge/score_l2.py`, `judge/vlm.py`, `judge/scores.py`: 판정 점수
5. `label/build.py`, `label/label_ui.py` (`label.ipynb`에서 실행), `label/import_labels.py`: 블라인드 수동 레이블링
6. `analyze.py calibrate`, `analyze.py heldout`: S_e 결합 모델 학습, 임계값 설정, 정확도 확인

### 반복 생성 (`analysis/task_loop/`)

배치 `b`마다 `draw.py` → `attacker_v2.py` → `generate.py` → `loop_layer0.py` → `loop_judge.py` → `review.py` →
`reward.py` 순서로 돌립니다. `summariser.py`가 판정 결과를 바탕으로 오류 유도 전략을 요약해 저장소에 넣고,
다음 배치의 T_a 작성에 씁니다. `smoke.py`는 소스 하나로 이 순서 전체를 점검합니다.

### VLM 판정 모델 선정 (`analysis/vlm_judge_screen/`)

`build_set.py` → `run_screen.py smoke` → `run_screen.py full` → `score_screen.py`. 선정 규칙은 `criteria.json`에 있습니다.

## 공개본에서 바꾼 것

- 개인 경로, 서버 이름, API 키 읽는 위치를 환경변수로 바꾸고 서버 전용 실행 스크립트를 뺐습니다. 판정·생성 로직은
  바꾸지 않았습니다.
- `task_comparison/`, `task_indistribution/`, `judge_layer_pilot/`의 일부 파일은 이 파이프라인이 쓰는 정의만 남긴
  축약본입니다(각 파일 첫머리에 표시). 남긴 정의는 원본과 같습니다.
- `prompts/`의 프롬프트 파일은 수정하지 않았습니다. 첫머리 `#` 줄은 LLM에 보내지 않는 주석입니다.
- `vlm_judge_screen/criteria.json`의 `plan` 항목(내부 계획 문서 경로)만 바꿨습니다. 그래서 이 파일의 sha256은
  원래 동결본과 다릅니다.
- 코드 주석의 `prereg N`은 내부 사전등록 문서의 절 번호이고, `user decision`은 연구 책임자의 결정 기록입니다.
  사전등록 문서는 공개하지 않았습니다.
