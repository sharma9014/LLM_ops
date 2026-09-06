import mlflow
import dagshub

from utils.mlflow_utils  import (
    CHAMPION,
    CHALLENGER,
    get_run_by_stage,
    promote_challenger,
)

dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

experiment_id = mlflow.get_experiment_by_name("LLMOps-app").experiment_id

challenger = get_run_by_stage(experiment_id=experiment_id, stage_name=CHALLENGER)
champion = get_run_by_stage(experiment_id=experiment_id, stage_name=CHAMPION)

print(f"current champion : {champion.info.run_id}  ({champion.info.run_name})")
print(f"challenger       : {challenger.info.run_id}  ({challenger.info.run_name})")

old_id, new_id = promote_challenger(experiment_id=experiment_id)

print(f"current champion : {champion.info.run_id}  ({champion.info.run_name})")
print(f"challenger       : {challenger.info.run_id}  ({challenger.info.run_name})")
