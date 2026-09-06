import dagshub
import mlflow

from utils.mlflow_utils  import (
    CHALLENGER,
    get_run_by_stage,
    reject_challenger)

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("LLMOps-app").experiment_id

challenger = get_run_by_stage(experiment_id=experiment_id, stage_name=CHALLENGER)

print(f"current challenger : {challenger.info.run_id}  ({challenger.info.run_name})")

reject_challenger(experiment_id=experiment_id)

print(f"cleared challenger tag from : {challenger.info.run_id}  ({challenger.info.run_name})")