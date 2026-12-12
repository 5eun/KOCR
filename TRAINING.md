# KoreanOCR 학습 및 실행

DGX Spark의 Linux 터미널에서 `datasets`가 있는 프로젝트 루트로 이동한 뒤 실행합니다. 글자 검출은 `datasets/bdb`, 초·중·종성 학습은 `datasets/origin`을 사용합니다.

## 공통 환경 설정

Python 3.12 가상환경에 CUDA 13.0용 PyTorch와 학습 패키지를 설치합니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install ultralytics pillow pyyaml
```

새 터미널에서 다시 실행할 때는 `source .venv/bin/activate`로 기존 환경을 활성화합니다.

## Python 스크립트로 실행

먼저 CUDA와 데이터셋을 확인합니다.

```bash
python train/test_ocr.py --check-env --check-data
```

점검에 통과하면 두 모델을 학습합니다.

```bash
python train/train_bdb.py
python train/train_jamo.py
```

기본 학습 상한은 YOLO 100 epoch, 자모 80 epoch입니다. 검증 성능 개선이 YOLO는 25 epoch, 자모는 15 epoch 동안 없으면 학습을 종료합니다. 스크립트의 `--epochs`와 `--patience`로 조정할 수 있습니다.

자모 모델은 기본적으로 5개 세트를 검증에 사용합니다. 현재 데이터와 시드 42에서 학습은 9,600장, 검증은 2,240장입니다. 이전 검증 세트 `set_04`와 `set_21`도 포함됩니다. 새 분할로 처음부터 학습한 가중치는 `runs/jamo/best_val5.pt`에 저장합니다.

AI Hub 손글씨를 추가하는 실험은 `python train/train_jamo.py --train-images 30000`으로 실행합니다. Git에 포함된 `datasets/aihub_jamo_train30k.json`에 추가 이미지 20,400장의 경로와 라벨이 있습니다. 전송용 `aihub_jamo_train30k_images.zip`을 DGX 체크아웃의 `datasets/`에 두면 첫 학습에서 자동으로 압축을 풉니다. PNG가 이미 추출돼 있다면 `--aihub-image-root`로 이미지 폴더를 지정할 수 있습니다. 기본 출력은 `runs/jamo/best_val5_train30000.pt`입니다. 다른 분할이나 학습 수량에는 `--aihub-metadata`로 원본 메타데이터 JSON을 지정하세요.

한 줄 이미지로 OCR을 확인합니다.

```bash
python train/test_ocr.py --image datasets/bdb/images/val/set_05_10.png --jamo-weights runs/jamo/best_val5.pt --show-boxes
```

기본 검출 가중치는 `runs/bdb/train-6/weights/best.pt`입니다. 새 YOLO 가중치를 평가할 때는 학습 마지막에 출력된 경로를 `--bdb-weights`로 지정합니다.

사전학습 가중치를 직접 준비한 경우 검출 학습을 `python train/train_bdb.py --model /경로/yolo11n.pt`로 실행합니다.

## 주피터 노트북으로 실행

공통 환경을 활성화한 상태에서 JupyterLab을 설치하고 실행합니다.

```bash
uv pip install jupyterlab
jupyter lab
```

브라우저에서 `KoreanOCR.ipynb`를 열고 위에서부터 **Shift+Enter**로 실행합니다. 기본 설정은 YOLO의 `train-6` 가중치를 사용하고 자모 모델만 학습합니다. YOLO를 다시 학습하려면 설정 셀의 `TRAIN_YOLO`를 `True`로 바꾸세요. YOLO 학습에 로컬 사전학습 가중치를 쓰려면 `PRETRAINED`에 파일 경로를 넣습니다.

노트북에서 학습 횟수와 조기 종료 기준은 첫 설정 셀의 `BDB_EPOCHS`, `JAMO_EPOCHS`, `BDB_PATIENCE`, `JAMO_PATIENCE`로 조정합니다.
자모 검증 세트 수는 `JAMO_VAL_SETS`로 조정합니다. 중성 혼동 행렬 셀은 같은 검증 세트를 사용해 학습한 체크포인트의 중성 및 음절 정확도를 표시합니다.

노트북의 `JAMO_TRAIN_IMAGES = 30_000`을 사용하면 검증셋 2,240장을 유지하면서 AI Hub 이미지를 추가합니다. DGX의 `datasets/`에 이미지 ZIP을 둔 뒤 설정 셀, 3절, 3.1절을 실행하세요. 3.1절은 같은 학습 표본으로 보정층을 학습하고 `best_val5_train30000_refined_4x4.pt`에 저장합니다. 기존 9,600장 조건은 `JAMO_TRAIN_IMAGES = None`으로 선택합니다. 프로젝트 폴더 밖에서 Jupyter를 실행한다면 환경 변수 `KOCR_ROOT`에 DGX의 Git 체크아웃 경로를 지정할 수 있습니다.
