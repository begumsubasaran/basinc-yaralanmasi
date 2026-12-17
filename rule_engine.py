from __future__ import annotations

import json
from pathlib import Path
from typing import Any


RULES_FILE = Path(__file__).with_name("treatment_rules.json")
LOW_CONFIDENCE_WARNING = (
    "Modelin güven düzeyi düşüktür. Sonuç uzman sağlık profesyoneli tarafından doğrulanmalıdır."
)


def load_rules() -> dict[str, dict[str, Any]]:
    """Load treatment rules from the local JSON knowledge base."""
    try:
        with RULES_FILE.open("r", encoding="utf-8") as file:
            rules = json.load(file)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Rules file not found: {RULES_FILE}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Rules file contains invalid JSON: {RULES_FILE}") from exc

    if not isinstance(rules, dict):
        raise ValueError("Rules file must contain a JSON object at the top level.")

    return rules


def get_confidence_level(confidence: float) -> str:
    """Return the Turkish confidence label for a model confidence score."""
    if confidence >= 0.70:
        return "Yüksek Güven"
    elif confidence >= 0.60:
        return "Orta Güven"
    else:
        return "Düşük Güven"


def get_recommendation(predicted_class: str, confidence: float) -> dict[str, Any]:
    """Build a clinical decision support response for the predicted pressure ulcer class."""
    if not isinstance(predicted_class, str) or not predicted_class:
        raise ValueError("predicted_class must be a non-empty string.")

    if not isinstance(confidence, int | float):
        raise TypeError("confidence must be a numeric value.")

    confidence_value = float(confidence)
    if not 0.0 <= confidence_value <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0.")

    rules = load_rules()
    if predicted_class not in rules:
        available_classes = ", ".join(sorted(rules))
        raise KeyError(
            f"Unknown predicted_class '{predicted_class}'. Available classes: {available_classes}"
        )

    class_rules = rules[predicted_class]
    title = class_rules.get("title")
    recommendations = class_rules.get("recommendations")

    if not isinstance(title, str) or not isinstance(recommendations, list):
        raise ValueError(f"Invalid rule format for class '{predicted_class}'.")

    return {
        "predicted_class": predicted_class,
        "title": title,
        "confidence": confidence_value,
        "confidence_percent": round(confidence_value * 100, 2),
        "confidence_level": get_confidence_level(confidence_value),
        "recommendations": recommendations,
        "warning": LOW_CONFIDENCE_WARNING if confidence_value < 0.70 else None,
    }


if __name__ == "__main__":
    result = get_recommendation(
        predicted_class="evre_3",
        confidence=0.8496,
    )

    print(result)
