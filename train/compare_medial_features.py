"""Compare frozen JamoCNN medial heads using coarse and fine spatial features."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

import train_jamo as jamo


PAIRS = (("ㅗ", "ㅛ"), ("ㅜ", "ㅠ"), ("ㅔ", "ㅖ"), ("ㅝ", "ㅟ"))


def split_features(model):
    pool_index = next(i for i, layer in enumerate(model.features)
                      if isinstance(layer, nn.AdaptiveAvgPool2d))
    return model.features[:pool_index], model.features[pool_index:]


@torch.no_grad()
def extract(model, rows):
    loader = DataLoader(jamo.JamoDataset(rows), batch_size=64)
    backbone, classifier = split_features(model)
    maps, labels, predictions = [], [], []
    for images, targets in loader:
        spatial = backbone(images)
        shared = classifier(spatial)
        maps.append(F.adaptive_avg_pool2d(spatial, (8, 8)))
        labels.append(targets)
        predictions.append(tuple(head(shared) for head in model.heads))
    return (torch.cat(maps), torch.cat(labels),
            tuple(torch.cat(logits) for logits in zip(*predictions)))


class MedialResidual(nn.Module):
    def __init__(self, channels, fine):
        super().__init__()
        self.fine = fine
        self.head = nn.Sequential(
            nn.Conv2d(channels, 16, 1),
            nn.GELU(),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(16 * 8 * 8, len(jamo.MEDIALS)),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, spatial, baseline):
        if not self.fine:
            spatial = F.interpolate(F.avg_pool2d(spatial, 2), size=(8, 8), mode="nearest")
        return baseline + self.head(spatial)


class RefinedJamo(nn.Module):
    def __init__(self, model, correction):
        super().__init__()
        self.backbone, self.classifier = split_features(model)
        self.heads = model.heads
        channels = next(layer.out_channels for layer in reversed(self.backbone)
                        if isinstance(layer, nn.Conv2d))
        self.medial_residual = MedialResidual(channels, correction["fine"])
        self.medial_residual.load_state_dict(correction["state_dict"])

    def forward(self, images):
        spatial = self.backbone(images)
        shared = self.classifier(spatial)
        initial, medial, final = (head(shared) for head in self.heads)
        spatial = F.adaptive_avg_pool2d(spatial, (8, 8))
        return initial, self.medial_residual(spatial, medial), final


def save_refined(path, checkpoint, residual):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save({**checkpoint, "medial_residual": {
            "fine": residual.fine,
            "state_dict": residual.state_dict(),
        }}, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def fit(spatial, targets, baseline, fine, epochs, seed):
    torch.manual_seed(seed)
    head = MedialResidual(spatial.shape[1], fine)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    for _ in range(epochs):
        for batch in torch.randperm(len(targets)).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(spatial[batch], baseline[batch]), targets[batch])
            loss.backward()
            optimizer.step()
    return head.eval()


def report(name, targets, outputs, original_medial):
    predictions = torch.stack([output.argmax(1) for output in outputs], dim=1)
    correct = predictions == targets
    medial = predictions[:, 1]
    saved = (correct[:, 1] & ~original_medial).sum().item()
    lost = (~correct[:, 1] & original_medial).sum().item()
    total = len(targets)
    print(f"{name}: medial={correct[:, 1].sum().item()}/{total} "
          f"syllable={correct.all(1).sum().item()}/{total} fixed={saved} regressed={lost}")
    pair_counts = []
    for first, second in PAIRS:
        i, k = jamo.MEDIALS.index(first), jamo.MEDIALS.index(second)
        forward = (targets[:, 1] == i) & (medial == k)
        reverse = (targets[:, 1] == k) & (medial == i)
        pair_counts.append(f"{first}↔{second}={(forward | reverse).sum().item()}")
    print("  pair confusions:", " ".join(pair_counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=jamo.DEFAULT_WEIGHTS)
    parser.add_argument("--labels", type=Path, default=jamo.DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--save-4x4", type=Path, help="Save the 4×4 model for test_ocr.py")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.save_4x4 is not None and args.save_4x4.resolve() == args.weights.resolve():
        parser.error("--save-4x4 must use a different path from --weights")

    torch.set_num_threads(4)
    checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
    if checkpoint["jamo"] != jamo.JAMO or checkpoint["image_size"] != 64:
        raise ValueError("Expected a 64px JamoCNN checkpoint with matching jamo order")
    model = jamo.make_model().eval()
    model.load_state_dict(checkpoint["state_dict"])
    training, validation = jamo.split_samples(jamo.load_samples(args.labels), 2, 42)
    test_maps, test_targets, baseline = extract(model, validation)
    original_medial = baseline[1].argmax(1) == test_targets[:, 1]
    report("64px baseline", test_targets, baseline, original_medial)
    train_maps, train_targets, train_logits = extract(model, training)
    print(f"Train={len(training)} validation={len(validation)} epochs={args.epochs}", flush=True)

    for fine in (False, True):
        head = fit(train_maps, train_targets[:, 1], train_logits[1], fine, args.epochs, 42)
        with torch.inference_mode():
            medial = torch.cat([head(spatial, logits) for spatial, logits in
                               zip(test_maps.split(128), baseline[1].split(128), strict=True)])
        report("8x8 residual" if fine else "4x4 residual", test_targets,
               (baseline[0], medial, baseline[2]), original_medial)
        if not fine and args.save_4x4 is not None:
            save_refined(args.save_4x4, checkpoint, head)
            print(f"Saved {args.save_4x4}", flush=True)


if __name__ == "__main__":
    main()
