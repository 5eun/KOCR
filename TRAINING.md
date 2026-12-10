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

한 줄 이미지로 OCR을 확인합니다.

```bash
python train/test_ocr.py --image datasets/bdb/images/val/set_05_10.png --show-boxes
```

YOLO를 재학습한 뒤에는 학습 마지막에 출력된 `best.pt` 경로를 `--bdb-weights`로 지정합니다.

```bash
python train/test_ocr.py --image datasets/bdb/images/val/set_05_10.png --bdb-weights runs/bdb/train2/weights/best.pt --show-boxes
```

사전학습 가중치를 직접 준비한 경우 검출 학습을 `python train/train_bdb.py --model /경로/yolo11n.pt`로 실행합니다.

## 주피터 노트북으로 실행

공통 환경을 활성화한 상태에서 JupyterLab을 설치하고 실행합니다.

```bash
uv pip install jupyterlab
jupyter lab
```

브라우저에서 `KoreanOCR.ipynb`를 열고 위에서부터 **Shift+Enter**로 실행합니다. 노트북은 환경과 데이터를 점검한 뒤 YOLO 학습, 자모 학습, 한 줄 OCR 테스트를 순서대로 진행합니다. 로컬 사전학습 가중치를 쓰려면 첫 설정 셀의 `PRETRAINED`에 파일 경로를 넣습니다.

노트북에서 학습 횟수와 조기 종료 기준은 첫 설정 셀의 `BDB_EPOCHS`, `JAMO_EPOCHS`, `BDB_PATIENCE`, `JAMO_PATIENCE`로 조정합니다.
