"""Проверяет блокировку baseline и выпуск candidate на фактических метриках."""

import uuid

from pipeline import release


def main():
    release.configure()
    refs = release.load("artifacts/mlflow_registry.json")["runs"]
    manifest = release.ROOT / "release_manifest.json"
    before = manifest.read_bytes() if manifest.exists() else None
    for name in ("baseline-logistic-regression", "candidate-logistic-regression-balanced"):
        version = refs[name]["model_version"]
        run_id = f"ci-{name}-{uuid.uuid4()}"
        release.prepare(run_id, version)
        release.evaluate(run_id, version)
        result = release.validate(run_id, version)
        if name == "baseline-logistic-regression":
            assert result["status"] == "FAIL" and "below" in result["reason"]
            try:
                release.publish(run_id, version)
            except ValueError as error:
                if "Quality gate failed; publish blocked" not in str(error):
                    raise
            else:
                raise RuntimeError("Baseline was published")
            assert (manifest.read_bytes() if manifest.exists() else None) == before
            print("Baseline: expected FAIL; publish blocked")
        else:
            assert result["status"] == "PASS"
            release.publish(run_id, version)
            print("Candidate: PASS; local release ready")


if __name__ == "__main__":
    main()
