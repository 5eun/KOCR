"""Train a shared handwritten Hangul classifier with three jamo outputs."""

import argparse
import json
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "datasets" / "origin" / "labels.json"
DEFAULT_WEIGHTS = ROOT / "runs" / "jamo" / "best.pt"
DEFAULT_VALIDATION_SETS = 5
IMAGE_SIZE = 64
SOURCE_MARGIN = 10
INITIALS = tuple("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
MEDIALS = tuple("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
FINALS = (None, *"ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")
JAMO = (INITIALS, MEDIALS, FINALS)
LABEL_ORDER = ["initial", "medial", "final"]
CLASS_INDEX = tuple({jamo: index for index, jamo in enumerate(group)} for group in JAMO)


def compose_hangul(initial, medial, final):
    syllable_index = (initial * len(MEDIALS) + medial) * len(FINALS) + final
    return chr(0xAC00 + syllable_index)


def load_samples(labels_path):
    labels_path = labels_path.resolve()
    image_root = labels_path.parent
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    if data["label_order"] != LABEL_ORDER:
        raise ValueError(f"Expected label order {LABEL_ORDER}")

    samples = []
    seen = set()
    for row in data["images"]:
        filename = row["image"]
        path = (image_root / filename).resolve()
        if not path.is_relative_to(image_root) or not path.is_file() or path in seen:
            raise ValueError(f"Missing, duplicate, or invalid image path: {filename}")
        jamo_labels = row["jamo"]
        try:
            target = tuple(mapping[jamo] for mapping, jamo in zip(CLASS_INDEX, jamo_labels, strict=True))
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid jamo label for {path.name}: {jamo_labels}") from error
        if compose_hangul(*target) != row["text"]:
            raise ValueError(f"Jamo and text do not match for {filename}")
        seen.add(path)
        samples.append((path, row["set_id"], target))
    if not samples:
        raise ValueError(f"No images listed in {labels_path}")
    return samples


def split_samples(samples, val_set_count, seed):
    set_ids = sorted({set_id for _, set_id, _ in samples})
    if not 0 < val_set_count < len(set_ids):
        raise ValueError("Validation set count must be between 1 and the number of sets minus 1")
    validation_ids = set(random.Random(seed).sample(set_ids, val_set_count))
    train = [sample for sample in samples if sample[1] not in validation_ids]
    validation = [sample for sample in samples if sample[1] in validation_ids]
    for axis, group in enumerate(JAMO):
        if {target[axis] for _, _, target in train} != set(range(len(group))):
            raise ValueError(f"Training split does not cover every {LABEL_ORDER[axis]} class")
    return train, validation


def select_device(device):
    import torch

    if device == "cpu":
        return torch.device("cpu")
    if not device.isascii() or not device.isdecimal():
        raise ValueError("Use a CUDA device index such as 0, or cpu")
    index = int(device)
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {index} is unavailable. Run test_ocr.py --check-env first.")
    return torch.device("cuda", index)


def glyph_tensor(image, image_size=IMAGE_SIZE):
    import torch

    gray = image.convert("L")
    glyph_size = image_size - 8
    glyph = ImageOps.contain(gray, (glyph_size, glyph_size), Image.Resampling.LANCZOS)
    offset = ((image_size - glyph.width) // 2, (image_size - glyph.height) // 2)
    canvas = Image.new("L", (image_size, image_size), 255)
    canvas.paste(glyph, offset)
    ink = bytearray(ImageOps.invert(canvas).tobytes())
    pixels = torch.frombuffer(ink, dtype=torch.uint8).reshape(1, image_size, image_size)
    return pixels.float() / 255


class JamoDataset:
    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import torch

        path, _, target = self.samples[index]
        with Image.open(path) as image:
            margin = SOURCE_MARGIN
            tight = image.crop((margin, margin, image.width - margin, image.height - margin))
            return glyph_tensor(tight), torch.tensor(target, dtype=torch.long)


def make_model():
    from torch import nn

    class JamoCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(128 * 4 * 4, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
            )
            self.heads = nn.ModuleList(nn.Linear(128, len(group)) for group in JAMO)

        def forward(self, images):
            features = self.features(images)
            return tuple(head(features) for head in self.heads)

    return JamoCNN()


def run_epoch(model, loader, device, optimizer=None):
    import torch
    from torch.nn import functional as F

    training = optimizer is not None
    model.train(training)
    losses = torch.zeros((), device=device)
    correct_jamo = torch.zeros(3, dtype=torch.long, device=device)
    correct_syllables = torch.zeros((), dtype=torch.long, device=device)
    total = 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            head_losses = (F.cross_entropy(output, targets[:, axis]) for axis, output in enumerate(outputs))
            loss = sum(head_losses) / len(JAMO)
            if training:
                loss.backward()
                optimizer.step()
            prediction = torch.stack([output.argmax(1) for output in outputs], dim=1)
            correct = prediction.eq(targets)
            correct_jamo += correct.sum(dim=0)
            correct_syllables += correct.all(dim=1).sum()
            batch_size = targets.shape[0]
            total += batch_size
            losses += loss.detach() * batch_size
    jamo_accuracy = [count / total for count in correct_jamo.tolist()]
    return losses.item() / total, jamo_accuracy, correct_syllables.item() / total


def save_checkpoint(path, model, validation_ids):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save({
            "state_dict": model.state_dict(),
            "jamo": JAMO,
            "image_size": IMAGE_SIZE,
            "validation_sets": tuple(validation_ids),
        }, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, help="Defaults to runs/jamo/best_val<N>.pt")
    parser.add_argument("--device", default="0", help="CUDA device index or cpu")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=15, help="Epochs without validation improvement; 0 disables")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--val-sets", type=int, default=DEFAULT_VALIDATION_SETS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.lr) <= 0 or args.workers < 0:
        parser.error("epochs, batch and learning rate must be positive; workers must be nonnegative")
    if args.patience < 0:
        parser.error("patience must be nonnegative")

    import torch
    from torch.utils.data import DataLoader

    device = select_device(args.device)
    torch.manual_seed(args.seed)
    train, validation = split_samples(load_samples(args.labels), args.val_sets, args.seed)
    validation_ids = sorted({set_id for _, set_id, _ in validation})
    output = args.output or DEFAULT_WEIGHTS.with_name(f"best_val{args.val_sets}.pt")
    print(f"{device}: {len(train)} train, {len(validation)} validation ({', '.join(validation_ids)})", flush=True)
    loader_options = {
        "batch_size": args.batch,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(JamoDataset(train), shuffle=True, **loader_options)
    val_loader = DataLoader(JamoDataset(validation), shuffle=False, **loader_options)
    model = make_model().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = None
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_loss, _, _ = run_epoch(model, train_loader, device, optimizer)
        val_loss, jamo_accuracy, syllable_accuracy = run_epoch(model, val_loader, device)
        initial, medial, final = jamo_accuracy
        print(
            f"{epoch:03d}/{args.epochs:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"initial={initial:.1%} medial={medial:.1%} final={final:.1%} syllable={syllable_accuracy:.1%}",
            flush=True,
        )
        score = (syllable_accuracy, -val_loss)
        if best is None or score > best:
            save_checkpoint(output, model, validation_ids)
            best = score
            best_epoch = epoch
        if args.patience and epoch - best_epoch >= args.patience:
            print(f"Early stopping at epoch {epoch}; best epoch was {best_epoch}.", flush=True)
            break
    print(f"Best jamo checkpoint: {output.resolve()}")


if __name__ == "__main__":
    main()
