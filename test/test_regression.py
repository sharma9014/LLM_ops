import pytest
from pathlib import Path
import json
import mlflow
import dagshub
from utils.mlflow_utils import get_run_info, get_metrics_from_stage
from typing import Literal

ROOT_DIR = Path(__file__).parent.parent
MULTIPLIER = 2

historical_run_path = ROOT_DIR / "historical_runs.json"
threshold_path = ROOT_DIR / "thresholds.json"

def get_latest_historical_runid(json_path: Path | str):
    if isinstance(json_path,str):
        json_path = Path(json_path)

    if json_path.exists():
        with open(json_path,"r") as file:
            print("fetching run_id")
            file_data = json.load(file)
            run_id = file_data[-1]["run_id"]
            return run_id

def load_thresholds(type:Literal["noise_threshold","historical_threshold"], 
                    json_path: Path | str):
    if isinstance(json_path,str):
        json_path = Path(json_path)

    if json_path.exists():
        with open(json_path,"r") as file:
            print("fetching thresholds")
            file_data = json.load(file)
            thresholds = file_data[type]
            return thresholds


# set dagshub

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

# set tracking uri

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("rag-app-exp").experiment_id

latest_run_id = get_latest_historical_runid(historical_run_path)
latest_metric = get_run_info(run_id=latest_run_id)

historical_thresholds = load_thresholds(type="historical_threshold",
                                       json_path=threshold_path)

noise_thresholds = load_thresholds(type="noise_threshold",
                                       json_path=threshold_path)

staging_metric = get_metrics_from_stage(experiment_id=experiment_id,
                                        stage_name="staging")


staging_metric_names = list(staging_metric.keys())
latest_metric_names = list(latest_metric.keys())

def test_similar_metric_name():
    assert staging_metric_names == latest_metric_names, "comparison metrics different, use same metrics for comparison only"
    if not staging_metric_names == latest_metric_names:
        pytest.exit(reason="Comparison metrics are different")

@pytest.mark.parametrize(argnames="metric",
                         argvalues=latest_metric_names)
def test_regression_on_metric(metric:str):
    historical_threshold = MULTIPLIER * historical_thresholds[metric]
    noise_threshold =  MULTIPLIER * noise_thresholds[metric]

    stage_value = staging_metric[metric]
    latest_value = latest_metric[metric]

    lower_bound = stage_value - (historical_threshold + noise_threshold)

    assert lower_bound > latest_value, f"Metric {metric} Regressed"