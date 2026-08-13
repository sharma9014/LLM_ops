import mlflow
import json
from pathlib import Path
import dagshub

# set path for json file

ROOT_DIR = Path(__file__).parent.parent

JSON_FILE_PATH = ROOT_DIR/ "historical_runs.json"

# set dagshub

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

# set tracking uri

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("rag-app-exp").experiment_id

def log_run_info(run_id:str, run_name:str):
    if JSON_FILE_PATH.exists():
        with open(JSON_FILE_PATH,"r") as file:
            historical_runs = json.load(file)
    else:
        historical_runs = []

    run_dict = {"run_id":run_id,
                "run_name":run_name}
    historical_runs.append(run_dict)
    with open(JSON_FILE_PATH,"w") as file:
        json.dump(historical_runs,file,indent=4)

def get_metrics_from_runs(tag_name:str, experiment_id:str):
    searched_runs = mlflow.search_runs(experiment_ids=[experiment_id],
                       filter_string=f"tags.phase = '{tag_name}'",
                       output_format="list")
    all_metrics = []

    for run in searched_runs:
        metrics_dict = run.data.metrics
        all_metrics.append(metrics_dict)

    return all_metrics

def get_metrics_from_stage(experiment_id:str,stage_name:str):
    run = mlflow.search_runs(experiment_ids=experiment_id,
                             filter_string=f"tags.stage = '{stage_name}'",
                             output_format="list")

    metrics = run[0].data.metrics
    return metrics

  
def get_run_info(run_id:str):
    run = mlflow.get_run(run_id=run_id)
    metrics = run.data.metrics
    return metrics