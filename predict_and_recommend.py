from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from evaluate_ensemble_only import (
    CHECKPOINT_PATHS,
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    initialize_model,
)
from rule_engine import get_recommendation


REPORTS_DIR = Path("reports")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-fold VGG16 ensemble inference and print treatment recommendations."
    )
    parser.add_argument("image_path", type=Path, help="Path to a single wound image.")
    return parser.parse_args()


def build_image_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_image(image_path: Path) -> Image.Image:
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if not image_path.is_file():
        raise ValueError(f"Image path is not a file: {image_path}")

    try:
        with Image.open(image_path) as image:
            return image.convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError(f"Unsupported or corrupted image file: {image_path}") from exc


def load_ensemble_models(device: torch.device) -> list[nn.Module]:
    missing_checkpoints = [path for path in CHECKPOINT_PATHS if not path.exists()]
    if missing_checkpoints:
        missing = ", ".join(str(path) for path in missing_checkpoints)
        raise FileNotFoundError(f"Missing checkpoint(s): {missing}")

    models_list: list[nn.Module] = []
    for checkpoint_path in CHECKPOINT_PATHS:
        model = initialize_model(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)

        state_dict: dict[str, Any]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")

        model.load_state_dict(state_dict)
        model.eval()
        models_list.append(model)

    return models_list


def predict_image(
    image_path: Path,
    models_list: list[nn.Module],
    device: torch.device,
) -> tuple[str, float]:
    image = load_image(image_path)
    transform = build_image_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)
    fold_probabilities = []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for model in models_list:
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(input_tensor)
                probabilities = torch.softmax(logits, dim=1)
            fold_probabilities.append(probabilities.cpu())

    mean_probabilities = torch.stack(fold_probabilities, dim=0).mean(dim=0).squeeze(0)
    confidence, predicted_index = torch.max(mean_probabilities, dim=0)
    predicted_class = CLASS_NAMES[int(predicted_index.item())]

    return predicted_class, float(confidence.item())


def format_report(recommendation: dict[str, Any]) -> str:
    lines = [
        "=========================================",
        "PRESSURE INJURY ASSESSMENT REPORT",
        "=========================================",
        "",
        "Predicted Stage:",
        str(recommendation["title"]),
        "",
        "Confidence:",
        f"{recommendation['confidence_percent']:.2f}%",
        "",
        "Confidence Level:",
        str(recommendation["confidence_level"]),
        "",
        "Recommended Treatment:",
        "",
    ]

    for index, item in enumerate(recommendation["recommendations"], start=1):
        lines.append(f"{index}. {item}")

    warning = recommendation.get("warning")
    if warning:
        lines.extend(["", "UYARI:"])
        lines.extend(str(warning).replace(". ", ".\n", 1).splitlines())
    lines.extend([
    "",
    "=========================================",
    "KLINIK SORUMLULUK UYARISI",
    "=========================================",
    "Bu sistem klinik karar desteği amacıyla geliştirilmiştir.",
    "Nihai tanı ve tedavi kararı sağlık profesyoneli tarafından verilmelidir."
    ])
    
    return "\n".join(lines)


def safe_report_path(image_path: Path) -> Path:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", image_path.stem).strip("._")
    if not safe_name:
        safe_name = "image"
    return REPORTS_DIR / f"report_{safe_name}.txt"


def save_report(report: str, image_path: Path) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = safe_report_path(image_path)
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models_list = load_ensemble_models(device)
    predicted_class, confidence = predict_image(args.image_path, models_list, device)
    recommendation = get_recommendation(predicted_class, confidence)
    report = format_report(recommendation)
    report_path = save_report(report, args.image_path)

    print(report)
    print()
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
