import mlflow
import json
from pathlib import Path
import dagshub
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

# set path for json file

ROOT_DIR = Path(__file__).parent.parent

JSON_FILE_PATH = ROOT_DIR/ "historical_runs.json"

# set dagshub

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

# set tracking uri

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("LLMOps-app").experiment_id

STAGE_TAG = "stage"
CHAMPION = "champion"
CHALLENGER = "challenger"   
ARCHIVED = "archived"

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

def find_run_by_stage(experiment_id:str, stage_name:str) -> list:
    return mlflow.search_runs(experiment_ids=experiment_id,
                              filter_string=f"tags.{STAGE_TAG} = '{stage_name}'",
                              output_format="list")

def get_run_by_stage(experiment_id:str, stage_name:str):
    runs = find_run_by_stage(experiment_id=experiment_id, stage_name=stage_name)
    if len(runs) != 1:
        raise RuntimeError(
            f"Expected exactly 1 run tagged {STAGE_TAG}={stage_name!r}, found {len(runs)}. "
            f"Fix the tags in the MLflow UI (bootstrap the champion, or clear stray challengers)."
        )
    return runs[0]

def set_stage(run_id:str, stage_name:str):
    MlflowClient().set_tag(run_id=run_id, key=STAGE_TAG, value=stage_name)

def clear_stage(run_id:str):
    MlflowClient().delete_tag(run_id=run_id, key=STAGE_TAG)

def demote_stale_challengers(experiment_id:str) -> int:
    stale = find_run_by_stage(experiment_id=experiment_id, stage_name=CHALLENGER)
    for run in stale:
        clear_stage(run.info.run_id, ARCHIVED)
    return len(stale)

def promote_challenger(experiment_id:str) -> tuple[str, str]:
    champion = get_run_by_stage(experiment_id=experiment_id, stage_name=CHAMPION)
    challenger = get_run_by_stage(experiment_id=experiment_id, stage_name=CHALLENGER)

    set_stage(champion.info.run_id, ARCHIVED)
    set_stage(challenger.info.run_id, CHAMPION)

    remaining = find_run_by_stage(experiment_id=experiment_id, stage_name=CHAMPION)
    if len(remaining) != 1:
        raise RuntimeError(
            f"Post-promotion invariant broken: {len(remaining)} runs tagged {STAGE_TAG}={CHAMPION!r}. "
            f"Inspect the MLflow UI immediately."
        )
    return champion.info.run_id, challenger.info.run_id

def reject_challenger(experiment_id:str) -> str:
    challenger = get_run_by_stage(experiment_id=experiment_id, stage_name=CHALLENGER)
    clear_stage(challenger.info.run_id)
    return challenger.info.run_id

if __name__ == "__main__":
    # Example usage

    dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

    mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")
    experiment_id = mlflow.get_experiment_by_name("LLMOps-app").experiment_id
    print(f"Experiment ID: {experiment_id}")



