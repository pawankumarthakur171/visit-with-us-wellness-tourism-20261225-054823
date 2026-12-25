"""Independently verify the archived MLflow tracking and release metadata."""
import json
from pathlib import Path
import mlflow

def main():
    db = Path("artifacts/tracking/tracking.db").resolve()
    assert db.is_file(), f"Missing tracking database: {db}"
    mlflow.set_tracking_uri("sqlite:///" + str(db))
    client = mlflow.MlflowClient()
    meta = json.loads(Path("deployment/model_metadata.json").read_text())
    run = client.get_run(meta["run_id"])
    assert run.info.status == "FINISHED", run.info.status
    version = client.get_model_version_by_alias("wellness-propensity", "validated")
    assert version.run_id == run.info.run_id, "Registry alias does not match release run"
    assert meta["gate_passed"]
    result = {"run_id": run.info.run_id, "status": run.info.status,
              "registry_version": version.version, "alias": "validated",
              "metrics": run.data.metrics, "release_test_metrics": meta["test_metrics"]}
    assert result["metrics"], "No tracked metrics"
    Path("reports").mkdir(exist_ok=True)
    Path("reports/mlflow_verification.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
