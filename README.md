# DeepfakeGenerator

> **DeepfakeGenerator**는 딥페이크(합성/조작) 연구를 위한 **데이터 생성 및 자동 라벨링(autolabel) 유틸리티 모음**입니다.  
> 현재는 특히 **이미지 인페인팅(inpainting) 기반 조작 데이터셋 생성 파이프라인**을 중심으로 구성되어 있습니다.
---

### 연차별 구성

| 연차 | 모달리티 | 코드 | 내용 |
|---|---|---|---|
| 1차년도 (2025) | 이미지 | `02_autolabel.py`, `analayze_meanvar.py`, `mscoco_gen_flux_sana.py` | 자동 라벨링, 이미지 생성 |
| 1차년도 (2025) | 이미지 | [`gen_inpaint_dataset`](gen_inpaint_dataset) | 인페인팅 기반 조작 데이터셋 생성 |
| 2차년도 (2026) | 이미지 | [`Image_Deepfake`](Image_Deepfake) | COCO 캡션 기반 이미지 생성·어노테이션, LOCO 그림자 오류 생성 |
| 2차년도 (2026) | 비디오 | [`Video_Deepfake/Physics_Error_Elicitation`](Video_Deepfake/Physics_Error_Elicitation) | 물리 오류 유도 비디오 합성과 오류 레이블링 |

### 1) Autolabel (자동 라벨링)
- 데이터 생성 과정에서 필요한 **마스크/영역/메타데이터 라벨**을 자동으로 생성/정리하기 위한 스크립트들을 포함합니다.

### 2) Image Inpainting Dataset Generator
- * Code: [`gen_inpaint_dataset`](https://github.com/anti-fake/DeepfakeGenerator/tree/main/gen_inpaint_dataset)
- * Description: 이미지 인페인팅(inpainting) 데이터셋을 생성하는 파이프라인
- * Main Source: [stable-diffusion-v1-5/stable-diffusion-inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) 기반

### 3) Physics Error Elicitation (2차년도, 비디오)
- * Code: [`Video_Deepfake/Physics_Error_Elicitation`](Video_Deepfake/Physics_Error_Elicitation)
- * Description: 실제 비디오의 첫 프레임과 캡션에서 오류 유도용 프롬프트를 작성하고, I2V 모델(Wan2.2, LTX-2, MAGI-1)로 물리 오류가 담긴 비디오를 생성한 뒤 VLM 판정으로 오류 여부와 범주 레이블을 붙이는 파이프라인


