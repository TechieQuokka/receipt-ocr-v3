# SROIE OCR Benchmark — PaddleOCR 3.x

PaddleOCR 3.x (PP-OCRv5) 를 사용한 SROIE2019 영수증 OCR 벤치마크입니다.

## 결과 요약

| 지표 | 값 |
|------|-----|
| Micro-F1 | **0.9227** |
| Macro-F1 | **0.9216** |
| Precision | 0.9156 |
| Recall | 0.9299 |
| Mean CER | **0.0291** |
| 평균 속도 | 535ms/img (1.9 fps) |

> 테스트셋 기준 (347장), GPU: NVIDIA GeForce RTX 3060

---

## 환경

| 패키지 | 버전 |
|--------|------|
| Python | 3.12 |
| paddlepaddle-gpu | 3.0.0 (CUDA 12.6) |
| paddleocr | 3.5.0 |
| paddlex | 3.5.1 |

---

## 디렉토리 구조

```
receipt_ocr_v3/
├── data/
│   └── SROIE2019/
│       ├── train/
│       │   ├── img/        # 영수증 이미지
│       │   ├── box/        # 바운딩박스 어노테이션
│       │   └── entities/   # key-value 엔티티
│       └── test/
│           ├── img/
│           ├── box/
│           └── entities/
├── results/
│   ├── sroie_test_results.json
│   └── visualizations/     # 예측(초록) vs GT(빨강) 시각화
├── ocr_sroie.py            # 메인 벤치마크 스크립트
├── setup_sroie.py
└── README.md
```

---

## 설치

```bash
# 가상환경 생성
conda create -n ocr python=3.12
conda activate ocr

# PaddlePaddle GPU (CUDA 12.6)
pip install paddlepaddle-gpu==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

# PaddleOCR
pip install paddleocr==3.5.0
```

---

## 사용법

**테스트셋 전체 벤치마크**
```bash
python ocr_sroie.py --split test --use_gpu
```

**이미지 수 제한**
```bash
python ocr_sroie.py --split test --max_images 10 --use_gpu
```

**단일 이미지 OCR**
```bash
python ocr_sroie.py --single_image data/SROIE2019/test/img/X00016469670.jpg --use_gpu
```

**train 셋 벤치마크**
```bash
python ocr_sroie.py --split train --use_gpu
```

**주요 옵션**

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| `--split` | `test` | `train` / `test` |
| `--max_images` | `-1` (전체) | 처리할 이미지 수 |
| `--use_gpu` | `False` | GPU 사용 |
| `--iou_thresh` | `0.5` | 박스 매칭 IoU 임계값 |
| `--rec_score_thresh` | `0.5` | 인식 confidence 임계값 |
| `--no_vis` | `False` | 시각화 저장 생략 |
| `--output_dir` | `./results` | 결과 저장 경로 |

---

## 출력

**JSON 결과** (`results/sroie_test_results.json`)
```json
{
  "model": "PaddleOCR-3.x (PP-OCRv5)",
  "dataset": "SROIE2019/test",
  "detection": {
    "micro_f1": 0.9227,
    "macro_f1": 0.9216,
    "micro_precision": 0.9156,
    "micro_recall": 0.9299
  },
  "recognition": {
    "mean_cer": 0.0291
  },
  "speed": {
    "avg_ms": 535.0,
    "fps": 1.9
  }
}
```

**시각화** (`results/visualizations/`)  
좌: 예측 박스 (초록) / 우: GT 박스 (빨강)

---

## 주요 구현 포인트

PaddleOCR 3.x는 내부적으로 문서 방향 보정(UVDoc)을 수행하는데, 이 과정에서 좌표계가 원본 이미지와 어긋나는 문제가 있습니다. 이를 해결하기 위해 아래 옵션을 비활성화하고 `dt_polys`(원본 좌표)를 사용합니다.

```python
PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
)
```

---

## 데이터셋

[SROIE2019 (ICDAR 2019)](https://rrc.cvc.uab.es/?ch=13) — 영수증 OCR 및 정보 추출 챌린지 데이터셋
