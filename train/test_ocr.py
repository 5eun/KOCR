"""Check the training environment and run single-line Hangul OCR."""

import argparse
import json
import math
import platform
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageOps

import train_bdb
import train_jamo


def show_command_version(command, *args):
    executable = shutil.which(command)
    if executable is None:
        print(f"{command}: not on PATH")
        return
    try:
        result = subprocess.run(
            [executable, *args],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        print(f"{command}: {error}")
        return
    print(result.stdout.strip())


def check_environment(device_arg, expected_cuda):
    print(f"Platform: {platform.system()} {platform.machine()}, Python {platform.python_version()}", flush=True)
    show_command_version("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv")
    show_command_version("nvcc", "--version")

    import torch

    build_cuda = torch.version.cuda
    gpu_available = torch.cuda.is_available()
    print(f"PyTorch {torch.__version__}: CUDA build {build_cuda}, GPU available {gpu_available}", flush=True)
    device = train_jamo.select_device(device_arg)
    if device.type == "cuda":
        cuda_major_minor = ".".join((build_cuda or "").split(".")[:2])
        if not cuda_major_minor or cuda_major_minor != expected_cuda:
            raise RuntimeError(f"Expected a PyTorch CUDA {expected_cuda} build, found {build_cuda}")
        print(f"CUDA device {device.index}: {torch.cuda.get_device_name(device)}")
        print(f"GPU compute capability: {torch.cuda.get_device_capability(device)}")

    import torchvision
    import ultralytics

    print(f"torchvision {torchvision.__version__}, Ultralytics {ultralytics.__version__}", flush=True)
    layer = torch.nn.Conv2d(1, 4, 3).to(device)
    image = torch.ones((2, 1, 32, 32), device=device)
    layer(image).square().mean().backward()
    if any(parameter.grad is None or not parameter.grad.isfinite().all().item() for parameter in layer.parameters()):
        raise RuntimeError("Convolution backward pass produced invalid gradients")
    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]], device=device)
    scores = torch.tensor([0.9, 0.8], device=device)
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("torchvision NMS returned unexpected results")
    print(f"Environment OK on {device}: convolution, backward pass, and torchvision NMS")


def check_data(bdb_config, jamo_labels):
    for split, (images, box_count) in train_bdb.check_bdb_dataset(bdb_config).items():
        for path in images:
            with Image.open(path) as image:
                image.verify()
        print(f"YOLO {split}: {len(images)} readable images, {box_count} valid boxes")
    samples = train_jamo.load_samples(jamo_labels)
    margin = train_jamo.SOURCE_MARGIN
    for path, _, _ in samples:
        with Image.open(path) as image:
            if min(image.size) <= 2 * margin:
                raise ValueError(f"Image is too small for the {margin}-pixel margins: {path}")
            image.verify()
    train, validation = train_jamo.split_samples(samples, train_jamo.DEFAULT_VALIDATION_SETS, seed=42)
    print(f"Jamo: {len(train)} train, {len(validation)} validation, valid Unicode composition")


def ordered_detections(boxes, scores, image_size):
    width, height = image_size
    detections = []
    for (x1, y1, x2, y2), score in zip(boxes, scores, strict=True):
        left, top = max(0, math.floor(x1)), max(0, math.floor(y1))
        right, bottom = min(width, math.ceil(x2)), min(height, math.ceil(y2))
        if left < right and top < bottom:
            detections.append(((left, top, right, bottom), score))
    return sorted(detections, key=lambda item: item[0][0] + item[0][2])


def recognize_line(image_path, bdb_weights, jamo_weights, device_arg, imgsz, confidence):
    import torch
    from ultralytics import YOLO

    device = train_jamo.select_device(device_arg)
    for path in (bdb_weights, jamo_weights):
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    detector = YOLO(str(bdb_weights), task="detect")
    result = detector.predict(
        source=image,
        device=str(device.index) if device.type == "cuda" else "cpu",
        imgsz=imgsz,
        conf=confidence,
        classes=[0],
        verbose=False,
    )[0]

    boxes = result.boxes.xyxy.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    detections = ordered_detections(boxes, scores, image.size)
    if not detections:
        return "", []

    checkpoint = torch.load(jamo_weights, map_location="cpu", weights_only=True)
    if checkpoint["jamo"] != train_jamo.JAMO or checkpoint["image_size"] != train_jamo.IMAGE_SIZE:
        raise ValueError("Jamo checkpoint uses a different class order or image size")
    classifier = train_jamo.make_model()
    classifier.load_state_dict(checkpoint["state_dict"])
    if "medial_residual" in checkpoint or "jamo_residuals" in checkpoint:
        from compare_medial_features import RefinedJamo

        classifier = RefinedJamo(classifier, checkpoint)
    classifier.to(device).eval()
    crops = [train_jamo.glyph_tensor(image.crop(box)) for box, _ in detections]
    batch = torch.stack(crops).to(device)
    with torch.inference_mode():
        outputs = classifier(batch)
        predictions = torch.stack([output.argmax(dim=1) for output in outputs], dim=1).cpu().tolist()

    records = []
    for (box, score), ids in zip(detections, predictions, strict=True):
        records.append(
            {
                "box_xyxy": box,
                "detector_confidence": round(score, 4),
                "jamo": [group[index] for group, index in zip(train_jamo.JAMO, ids, strict=True)],
                "text": train_jamo.compose_hangul(*ids),
            }
        )
    return "".join(record["text"] for record in records), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-env", action="store_true", help="Verify the installed libraries and run compute checks")
    parser.add_argument("--check-data", action="store_true", help="Validate both training datasets without loading PyTorch")
    parser.add_argument("--expected-cuda", default="13.0", help="Expected PyTorch CUDA build (major.minor)")
    parser.add_argument("--device", default="0", help="CUDA device index or cpu")
    parser.add_argument("--data", type=Path, default=train_bdb.DEFAULT_DATA)
    parser.add_argument("--labels", type=Path, default=train_jamo.DEFAULT_DATA)
    parser.add_argument("--image", type=Path, help="A single-line image to run through both trained models")
    parser.add_argument("--bdb-weights", type=Path, default=train_bdb.DEFAULT_WEIGHTS)
    parser.add_argument("--jamo-weights", type=Path, default=train_jamo.DEFAULT_WEIGHTS)
    parser.add_argument("--imgsz", type=int, default=train_bdb.DEFAULT_IMGSZ)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--show-boxes", action="store_true", help="Print per-box results as JSON")
    parser.add_argument("--expected", help="Fail if inference differs from this Hangul transcription")
    args = parser.parse_args()
    if not (args.check_env or args.check_data or args.image):
        parser.error("choose --check-env, --check-data, or --image")
    if args.image is None and (args.show_boxes or args.expected is not None):
        parser.error("--show-boxes and --expected require --image")
    if args.imgsz <= 0 or not 0 < args.conf < 1:
        parser.error("--imgsz must be positive and --conf must be between 0 and 1")
    try:
        if args.check_data:
            check_data(args.data, args.labels)
        if args.check_env:
            check_environment(args.device, args.expected_cuda)
        if args.image:
            text, records = recognize_line(
                args.image, args.bdb_weights, args.jamo_weights, args.device, args.imgsz, args.conf
            )
            print(text)
            if args.show_boxes:
                print(json.dumps(records, ensure_ascii=False, indent=2))
            if args.expected is not None:
                expected = "".join(re.findall(r"[가-힣]", args.expected))
                if text != expected:
                    raise RuntimeError(f"Expected {expected!r}, got {text!r}")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Check failed: {error}\n")


if __name__ == "__main__":
    main()
