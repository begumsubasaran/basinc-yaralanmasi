"""
Lightweight inference-only evaluation for the 5-fold VGG16 ensemble.

This script never retrains or fine-tunes. It loads the saved fold checkpoints,
averages test-set probabilities, and reports final held-out test metrics.

Run:
    python evaluate_ensemble_only.py
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from torchvision.models import VGG16_Weights


TEST_ROOT = Path("dataset_split_eski") / "test"
MODEL_DIR = Path("models")
CHECKPOINT_PATHS = [
    MODEL_DIR / "vgg16_fold1.pth",
    MODEL_DIR / "vgg16_fold2.pth",
    MODEL_DIR / "vgg16_fold3.pth",
    MODEL_DIR / "vgg16_fold4.pth",
    MODEL_DIR / "vgg16_fold5.pth",
]
CONFUSION_MATRIX_PATH = Path("ensemble_confusion_matrix.png")

BATCH_SIZE = 16
NUM_WORKERS = 4
INPUT_SIZE = 300

CLASS_NAMES = [
    "evre_1",
    "evre_2",
    "evre_3",
    "evre_4",
    "derin_doku_hasari",
    "evrelendirilemez",
]

CLASS_DIR_ALIASES = {
    "derin_doku_hasari": [
        "derin_doku_hasari",
        "derin_doku_hasarı",
        "derrin_doku_hasarı",
        "derin_doku_hasarÄ±",
        "derrin_doku_hasarÄ±",
    ],
}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class SplitPressureUlcerImageFolder(datasets.ImageFolder):
    """ImageFolder restricted to the six canonical target classes."""

    def find_classes(self, directory: str):
        existing_dirs = {
            entry.name
            for entry in os.scandir(directory)
            if entry.is_dir()
        }
        resolved_dir_to_class = {}
        missing_classes = []

        for class_name in CLASS_NAMES:
            candidates = CLASS_DIR_ALIASES.get(class_name, [class_name])
            resolved_name = next(
                (candidate for candidate in candidates if candidate in existing_dirs),
                None,
            )
            if resolved_name is None:
                missing_classes.append(class_name)
            else:
                resolved_dir_to_class[resolved_name] = class_name

        if missing_classes:
            raise FileNotFoundError(
                f"Missing required class folder(s) in '{directory}': "
                f"{', '.join(missing_classes)}"
            )

        self.resolved_dir_to_class = resolved_dir_to_class
        class_to_idx = {class_name: index for index, class_name in enumerate(CLASS_NAMES)}
        return CLASS_NAMES, class_to_idx

    def make_dataset(
        self,
        directory: str,
        class_to_idx: dict[str, int],
        extensions=None,
        is_valid_file=None,
        allow_empty: bool = False,
    ):
        """Build samples from target class folders only."""
        directory_path = Path(directory)
        instances = []

        for resolved_dir_name, canonical_class_name in self.resolved_dir_to_class.items():
            target_dir = directory_path / resolved_dir_name
            class_index = class_to_idx[canonical_class_name]
            for root, _, file_names in sorted(os.walk(target_dir, followlinks=True)):
                for file_name in sorted(file_names):
                    path = os.path.join(root, file_name)
                    if is_valid_file is not None:
                        valid_file = is_valid_file(path)
                    else:
                        valid_file = datasets.folder.has_file_allowed_extension(
                            path,
                            extensions,
                        )
                    if valid_file:
                        instances.append((path, class_index))

        if not instances and not allow_empty:
            raise FileNotFoundError(f"No valid test images found in: {directory}")

        return instances


def build_test_loader() -> DataLoader:
    """Create deterministic held-out test dataloader."""
    if not TEST_ROOT.exists():
        raise FileNotFoundError(f"Test split not found: {TEST_ROOT}")

    transform = transforms.Compose([
        transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    dataset = SplitPressureUlcerImageFolder(root=str(TEST_ROOT), transform=transform)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
    )


def initialize_model(device: torch.device) -> nn.Module:
    """Create the VGG16 architecture used by fold checkpoints."""
    model = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
    model.classifier = nn.Sequential(
        nn.Linear(25088, 2048),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(2048, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.4),
        nn.Linear(512, len(CLASS_NAMES)),
    )
    return model.to(device)


def load_models(device: torch.device) -> list[nn.Module]:
    """Load all fold checkpoints."""
    missing = [path for path in CHECKPOINT_PATHS if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing checkpoint(s): " + ", ".join(str(path) for path in missing)
        )

    models_list = []
    for checkpoint_path in CHECKPOINT_PATHS:
        model = initialize_model(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        models_list.append(model)
        print(f"Loaded: {checkpoint_path}")
    return models_list


def evaluate_ensemble(
    models_list: list[nn.Module],
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Average probabilities from all fold models on the test set."""
    labels_all = []
    predictions_all = []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            fold_probabilities = []
            for model in models_list:
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = model(inputs)
                    probabilities = torch.softmax(logits, dim=1)
                fold_probabilities.append(probabilities.cpu())

            mean_probabilities = torch.stack(fold_probabilities, dim=0).mean(dim=0)
            predictions = mean_probabilities.argmax(dim=1).numpy()
            predictions_all.extend(predictions.tolist())
            labels_all.extend(labels.numpy().tolist())

    return np.array(labels_all), np.array(predictions_all)


def save_confusion_matrix(labels: np.ndarray, predictions: np.ndarray) -> None:
    """Save ensemble confusion matrix as a PNG figure."""
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(CLASS_NAMES))))

    plt.figure(figsize=(9, 8))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("5-Fold Ensemble Test Confusion Matrix")
    plt.colorbar()

    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(tick_marks, CLASS_NAMES)

    threshold = matrix.max() / 2 if matrix.max() > 0 else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Detected device: {device}")
    if torch.cuda.is_available():
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    dataloader = build_test_loader()
    models_list = load_models(device)
    labels, predictions = evaluate_ensemble(models_list, dataloader, device)

    accuracy = accuracy_score(labels, predictions)
    matrix = confusion_matrix(labels, predictions, labels=list(range(len(CLASS_NAMES))))
    report = classification_report(
        labels,
        predictions,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    print(f"Ensemble test accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(report)
    print("Confusion matrix:")
    print(matrix)

    save_confusion_matrix(labels, predictions)
    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
