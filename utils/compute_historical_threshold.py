import dagshub
import mlflow
from utils.mlflow_utils import get_metrics_from_runs
import numpy as np
from pathlib import Path
import json

ROOT_DIR = Path(__file__).parent.parent

THRESH_PATH = ROOT_DIR/ "thresholds.json"

def save_thresholds(json_path,stds):
    if json_path.exists():
        with open(json_path,"r") as file:
            thresholds = json.load(file)
            noide_threshold = thresholds.get("noise_threshold")
            historical_threshold = thresholds.get("historical_threshold")

    thresholds = {}
    thresholds["noise_threshold"] = noide_threshold
    thresholds["historical_threshold"] = stds

    with open(json_path,"w") as file:
        json.dump(thresholds,file,indent=4)


def calculate_historical_threshold(metrics:list[dict[str,float]]):
    all_metric = []
    for metric in metrics:
        metric_name = list(metric.keys())
        metric_value = list(metric.values())

        all_metric.append(metric_value)
    
    metric_name = list(metric_name)

    matrix = np.array(all_metric)
    stds = np.std(matrix,axis=0,ddof=1).tolist()

    return {key:val for key,val in zip(metric_name,stds)}

# set dagshub

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

# set tracking uri

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("rag-app-exp").experiment_id

all_metrics = get_metrics_from_runs(tag_name="historical_threshold",experiment_id=experiment_id)

stds = calculate_historical_threshold(metrics=all_metrics)

save_thresholds(THRESH_PATH,stds=stds)