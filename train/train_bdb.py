"""Fine-tune a pretrained YOLO detector for single Hangul syllable boxes."""

import argparse
import math
from pathlib import Path

from train_jamo import ROOT, select_device


DEFAULT_DATA = ROOT / "datasets" / "bdb" / "data.yaml"
DEFAULT_IMGSZ = 1280
RUNS = ROOT / "runs" / "bdb"
DEFAULT_WEIGHTS = RUNS / "train-6" / "weights" / "best.pt"
IMAGE_EXTENSIONS = {".png", ".jpg"}


def count_valid_boxes(label_path):
    lines = label_path.read_text(encoding="ascii").splitlines()
    tolerance = 1e-6
    for line in lines:
        fields = line.split()

        if len(fields) != 5 or fields[0] != "0":
            raise ValueError(f"Invalid YOLO label: {label_path}")
        center_x, center_y, width, height = map(float, fields[1:])

        if not all(map(math.isfinite, (center_x, center_y, width, height))):
            raise ValueError(f"Invalid YOLO label: {label_path}")

        left, right = center_x - width / 2, center_x + width / 2
        top, bottom = center_y - height / 2, center_y + height / 2
        valid_size = 0 < width <= 1 and 0 < height <= 1
        within_image = (
            -tolerance <= left <= right <= 1 + tolerance
            and -tolerance <= top <= bottom <= 1 + tolerance
        )
        if not (valid_size and within_image):
            raise ValueError(f"Box falls outside the image: {label_path}")
    return len(lines)


def check_bdb_dataset(config_path):
    import yaml

    config_path = config_path.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    names = config["names"]
    if names not in ({0: "hangul_char"}, ["hangul_char"]):
        raise ValueError("The detector data must have one class, 0: hangul_char")
    root = config_path.parent / config.get("path", "")
    stats = {}
    for split in ("train", "val"):
        image_dir = root / config[split]
        if image_dir.parent.name != "images":
            raise ValueError(f"Expected an images/{split} directory")
        label_dir = image_dir.parent.parent / "labels" / image_dir.name
        images = [
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        image_stems = {path.stem for path in images}
        if not images or len(image_stems) != len(images):
            raise ValueError(f"Missing images or duplicate image names in {image_dir}")
        labels = list(label_dir.glob("*.txt"))
        if {path.stem for path in labels} != image_stems:
            raise ValueError(f"Each {split} image must have a matching TXT label")
        box_count = sum(count_valid_boxes(path) for path in labels)
        if box_count == 0:
            raise ValueError(f"{split} must contain at least one labeled Hangul syllable")
        stats[split] = (images, box_count)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained model name or local checkpoint path")
    parser.add_argument("--device", default="0", help="CUDA device index or cpu")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=25, help="Epochs without validation improvement")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--name", default="train", help="Run name under runs/bdb")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.imgsz, args.batch) <= 0 or args.workers < 0:
        parser.error("epochs, image size and batch must be positive; workers must be nonnegative")
    if args.patience < 0:
        parser.error("patience must be nonnegative")
    if not args.model.lower().endswith(".pt"):
        parser.error("--model must identify a pretrained .pt checkpoint")

    data = args.data.resolve()
    stats = check_bdb_dataset(data)
    for split, (images, boxes) in stats.items():
        print(f"{split}: {len(images)} images, {boxes} boxes", flush=True)
    device = select_device(args.device)

    from ultralytics import YOLO

    detector = YOLO(args.model, task="detect")
    detector.train(
        data=str(data),
        device=str(device.index) if device.type == "cuda" else "cpu",
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        project=str(RUNS),
        name=args.name,
        seed=args.seed,
        pretrained=True,
        amp=False,
        # Preserve character orientation and the large-background layout.
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        translate=0.02,
        scale=0.10,
    )
    print(f"Best detector checkpoint: {detector.trainer.best}")


if __name__ == "__main__":
    main()
