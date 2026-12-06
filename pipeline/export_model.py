"""Экспорт активной зарегистрированной модели в локальный пакет."""

import os
import argparse
import json
import shutil
from pathlib import Path

import mlflow

from app.model import load_active_model, package_checksums


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=".deploy/portable")
    args = parser.parse_args()
    if os.getenv("MODEL_PACKAGE_PATH"):
        parser.error("Export requires Registry mode; unset MODEL_PACKAGE_PATH")
    manifest_path = Path(os.getenv("RELEASE_MANIFEST_PATH", ".release/release_manifest.json"))
    _, metadata = load_active_model()
    source = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{metadata['model_name']}/{metadata['model_version']}"
    )
    output = Path(args.output)
    if output.exists():
        existing = json.loads((output / "release_manifest.json").read_text())
        current = json.loads(manifest_path.read_text())
        checksums = json.loads((output / "checksums.json").read_text())
        if existing != current or package_checksums(output) != checksums:
            raise ValueError("Existing package differs or is damaged; use a new location")
        print(f"Existing package matches {metadata['model_name']} version {metadata['model_version']}")
        return
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, output / "model", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copyfile(manifest_path, output / "release_manifest.json")
    checksums = package_checksums(output)
    (output / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")
    print(f"Exported {metadata['model_name']} version {metadata['model_version']} to {output}")


if __name__ == "__main__":
    main()
