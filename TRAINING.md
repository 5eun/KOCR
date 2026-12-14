# KoreanOCR 제출용 실행 안내

## 실행

1. DGX에서 KOCR을 클론하고 JupyterLab에서 저장소 폴더를 엽니다.
2. `KoreanOCR.ipynb` 옆에 `dataset.zip`을 업로드합니다. 노트북이 `datasets/`에 압축을 해제합니다.
3. 기존 CUDA용 PyTorch가 설치된 커널에서 `KoreanOCR.ipynb`를 열고 **Run → Run All Cells**를 선택합니다.
4. 학습이 끝나면 마지막 셀의 캔버스에 한 줄로 쓰고 **인식**을 누릅니다. 로그를 남기려면 실행이 끝난 노트북을 저장합니다.

DGX 커널에 PyTorch와 torchvision이 없다면, CUDA 13.0 환경에서는 아래처럼 설치해 커널을 준비합니다.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install jupyterlab ipykernel ultralytics==8.4.234 ipycanvas ipywidgets matplotlib Pillow PyYAML
jupyter lab
```

## 데이터 및 로그

`dataset.zip`은 글자 검출 이미지와 YOLO 라벨, 자모 분류 원본과 라벨, 3만 장 실험에 사용한 AI Hub 이미지 20,400장과 표본 목록을 포함합니다.
자모 분류 학습은 30,000장, 검증은 2,240장을 사용합니다.

매 실행은 새 `runs/<실행시각>/` 폴더에 결과를 저장합니다.

- `yolo/results.csv`와 `yolo/weights/best.pt`
- `jamo_epochs.csv`와 `jamo_best.pt`
- `refinement_epochs.csv`, `validation.txt`, `jamo_refined_4x4.pt`

YOLO는 `yolo11n.yaml`에서 무작위 가중치로 시작합니다. 마지막 OCR 셀은 그 실행에서 저장한 YOLO 및 4×4 보정 자모 모델을 사용합니다.
