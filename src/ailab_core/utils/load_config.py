from pathlib import Path
from typing import Dict, Tuple
import json


def load_config(config_path: Path | None = None) -> Tuple[Dict, Dict, Dict, float]:
    package_root = Path(__file__).resolve().parents[1]
    repository_root = package_root.parents[1]

    if config_path is None:
        config_path = package_root / "config" / "config.json"
    else:
        config_path = Path(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    linear_defaults = config.get("model_defaults", {}).get("linear", {})
    logistic_defaults = config.get("model_defaults", {}).get("logistic", {})
    default_threshold = config.get("correlation_threshold", 0.30)
    datasets = config.get("datasets", {})

    for dataset_config in datasets.values():
        raw_path = Path(dataset_config["path"])
        if raw_path.is_absolute():
            dataset_path = raw_path
        else:
            # Prefer dataset paths distributed with the package, but fall back to the
            # repository root (where datasets live in development).
            candidate_paths = [package_root / raw_path, repository_root / raw_path]
            dataset_path = next((candidate for candidate in candidate_paths if candidate.exists()), candidate_paths[0])

        dataset_config["path"] = dataset_path

        if dataset_config.get("target_mapping") == "AUTO_LETTERS_A_Z":
            dataset_config["target_mapping"] = {chr(ord("A") + i): float(i) for i in range(26)}

    return datasets, linear_defaults, logistic_defaults, default_threshold
