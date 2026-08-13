import pytest
from pathlib import Path
import json
import mlflow
import dagshub
from utils.mlflow_utils import get_run_info, get_metrics_from_stage
from typing import Literal

ROOT_DIR = Path(__file__).parent.parent

historical_run_json_path = ROOT_DIR / "historical_runs.json"

TARGET_STAGE = "staging"

def get_latest_runid(path: Path | str):
    if isinstance(path,str):
        json_path = Path(path)

    if json_path.exists():
        with open(json_path,"r") as file:
            file_data = json.load(file)
            run_id = file_data[-1]["run_id"]
            return run_id

# set dagshub

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

# set tracking uri

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("rag-app-exp").experiment_id

latest_run_id = get_latest_runid(path=historical_run_json_path)
latest_metric = get_run_info(run_id=latest_run_id)

staging_metric = get_metrics_from_stage(experiment_id=experiment_id,
                                        stage_name="staging")


staging_metric_name = list(staging_metric.keys())
latest_metric_name = list(staging_metric.keys())

def test_similar_metric_name():
    assert staging_metric == latest_metric , "comparison metrics different, use same metrics for comparison only"
    if not staging_metric == latest_metric:
        pytest.exit(reason="Comparison metrics are different")


@pytest.mark.parametrize(argnames="metric",
                         argvalues=latest_metric_name)

def test_promotion_on_metric(metric:str):

    stage_value = staging_metric[metric]
    latest_value = latest_metric[metric]

    assert latest_value >= stage_value, f"Metric {metric} not better than the current best"

