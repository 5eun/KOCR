"""Compare spatial corrections to a frozen JamoCNN."""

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
    device = next(model.parameters()).device
    maps, labels, predictions = [], [], []
    for images, targets in loader:
        spatial = backbone(images.to(device))
        shared = classifier(spatial)
        maps.append(F.adaptive_avg_pool2d(spatial, (8, 8)))
        labels.append(targets.to(device))
        predictions.append(tuple(head(shared) for head in model.heads))
    return (torch.cat(maps), torch.cat(labels),
            tuple(torch.cat(logits) for logits in zip(*predictions)))


class SpatialResidual(nn.Module):
    def __init__(self, channels, fine, classes):
        super().__init__()
        self.fine = fine
        self.head = nn.Sequential(
            nn.Conv2d(channels, 16, 1),
            nn.GELU(),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(16 * 8 * 8, classes),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, spatial, baseline):
        if not self.fine:
            spatial = F.interpolate(F.avg_pool2d(spatial, 2), size=(8, 8), mode="nearest")
        return baseline + self.head(spatial)


class RefinedJamo(nn.Module):
    def __init__(self, model, checkpoint):
        super().__init__()
        self.backbone, self.classifier = split_features(model)
        self.heads = model.heads
        channels = next(layer.out_channels for layer in reversed(self.backbone)
                        if isinstance(layer, nn.Conv2d))
        corrections = checkpoint.get("jamo_residuals")
        if corrections is None:
            corrections = {"medial": checkpoint["medial_residual"]}
        self.residuals = nn.ModuleDict()
        for label, correction in corrections.items():
            axis = jamo.LABEL_ORDER.index(label)
            residual = SpatialResidual(channels, correction["fine"], self.heads[axis].out_features)
            residual.load_state_dict(correction["state_dict"])
            self.residuals[label] = residual

    def forward(self, images):
        spatial = self.backbone(images)
        shared = self.classifier(spatial)
        spatial = F.adaptive_avg_pool2d(spatial, (8, 8))
        logits = (head(shared) for head in self.heads)
        return tuple(self.residuals[label](spatial, scores) if label in self.residuals else scores
                     for label, scores in zip(jamo.LABEL_ORDER, logits, strict=True))


def save_refined(path, checkpoint, **corrections):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        torch.save({**checkpoint, **corrections}, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def fit(spatial, targets, baseline, fine, epochs, seed):
    torch.manual_seed(seed)
    head = SpatialResidual(spatial.shape[1], fine, baseline.shape[1]).to(spatial.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    for _ in range(epochs):
        for batch in torch.randperm(len(targets), device=spatial.device).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(spatial[batch], baseline[batch]), targets[batch])
            loss.backward()
            optimizer.step()
    return head.eval()


def compare_all_jamo(weights, labels, output, val_sets, seed, epochs, device,
                     train_images=None, aihub_metadata=jamo.DEFAULT_AIHUB_SAMPLES, aihub_image_root=None):
    if output.resolve() == weights.resolve():
        raise ValueError("Use a different output path for refined weights.")
    if epochs < 1:
        raise ValueError("Refinement epochs must be positive.")
    training, validation = jamo.split_samples(jamo.load_samples(labels), val_sets, seed)
    validation_ids = tuple(sorted({set_id for _, set_id, _ in validation}))
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint["jamo"] != jamo.JAMO or checkpoint["image_size"] != jamo.IMAGE_SIZE:
        raise ValueError("Expected a compatible 64px JamoCNN checkpoint.")
    if checkpoint.get("validation_sets") != validation_ids:
        raise ValueError("Start from a base model trained with these validation sets.")
    if "medial_residual" in checkpoint or "jamo_residuals" in checkpoint:
        raise ValueError("Start from the base model checkpoint.")
    training, extra_training = jamo.expand_training(
        training, validation, aihub_metadata, train_images, seed, aihub_image_root
    )
    if checkpoint.get("extra_training") != extra_training:
        raise ValueError("Start from a base model trained with these same extra images.")
    model = jamo.make_model().to(device).eval()
    model.load_state_dict(checkpoint["state_dict"])
    print(f"{len(training)} train, {len(validation)} validation ({', '.join(validation_ids)})", flush=True)
    train_maps, train_targets, train_logits = extract(model, training)
    test_maps, test_targets, baseline = extract(model, validation)
    seen = {target for _, _, target in training}
    unseen = torch.tensor([target not in seen for _, _, target in validation], device=device)

    corrections = {}
    refined = []
    for axis, label in enumerate(jamo.LABEL_ORDER):
        head = fit(train_maps, train_targets[:, axis], train_logits[axis], False, epochs, seed)
        with torch.inference_mode():
            refined.append(torch.cat([head(maps, logits) for maps, logits in
                                      zip(test_maps.split(128), baseline[axis].split(128), strict=True)]))
        corrections[label] = {"fine": head.fine, "state_dict": head.cpu().state_dict()}
        print(f"Trained {label} correction", flush=True)
    for name, outputs in (("Baseline", baseline), ("Refined 4x4", refined)):
        correct = torch.stack([scores.argmax(1) for scores in outputs], dim=1) == test_targets
        scores = " ".join(f"{label}={score:.1%}"
                          for label, score in zip(jamo.LABEL_ORDER, correct.float().mean(0).tolist()))
        exact = correct.all(dim=1)
        print(f"{name}: {scores} syllable={exact.float().mean().item():.1%} "
              f"({exact.sum().item()}/{len(validation)}), unseen={(exact & unseen).sum().item()}/{unseen.sum().item()}")
    save_refined(output, checkpoint, jamo_residuals=corrections)
    print(f"Saved {output}", flush=True)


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
    validation_ids = tuple(sorted({set_id for _, set_id, _ in validation}))
    if checkpoint.get("validation_sets", validation_ids) != validation_ids:
        raise ValueError("Use the notebook refinement cell for checkpoints from the expanded split.")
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
            save_refined(args.save_4x4, checkpoint,
                         medial_residual={"fine": head.fine, "state_dict": head.state_dict()})
            print(f"Saved {args.save_4x4}", flush=True)


if __name__ == "__main__":
    main()
