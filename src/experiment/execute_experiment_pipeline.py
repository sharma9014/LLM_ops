from data.generate_eval_dataset import generate_eval_dataset
from evals.application_evals.evaluate_rag_app import evaluate_rag_app
from dotenv import load_dotenv
from config.config_validator import param_config
from pathlib import Path
import json
from langfuse import get_client
from typing import Literal
import mlflow
import dagshub
import json
from utils.mlflow_utils import log_run_info

load_dotenv()

ROOT_DIR = Path(__file__).parent.parent.parent

def flatten_params(param_dict: dict) -> dict:
    config_dict = {}

    for key,value in param_dict.items():
        if isinstance(value,dict):
            config_dict.update(flatten_params(value))
        else:
            if key in config_dict:
                raise ValueError(f"Duplicate key found: {key}")
            config_dict[key] = value

    return config_dict

def get_latest_results(dir_path: Path | str, pattern: str):
    if isinstance(dir_path, str):
        dir_path = Path(dir_path)
    
    if not dir_path.is_dir():
        raise ValueError("Provided path is not a directory")

    filenames = []
    
    files = dir_path.glob(pattern)
    for file in files:
        filenames.append(file.stem)
        
    return max(filenames)

def get_metrics_from_results(results_json) -> dict:
    metric = {}
    with open(results_json,"r") as file:
        metrics_result = json.load(file)["metricsScores"]

    for result in metrics_result:
        metric_name = result["metric"].removesuffix("[GEval]") if "[GEval]" in result["metric"] else result["metric"].strip()
        scores = result["scores"]
        avg_scores = round(sum(scores)/len(scores), 2)

        metric[metric_name] = avg_scores

    return metric

def import_system_prompt(label="staging") -> str:
    langfuse = get_client()

    prompt = langfuse.get_prompt(
        name="rag_app_system_prompt",
        type="text",
        label=label
    )

    return prompt.prompt

def load_artifact_name(artifact_type: Literal["eval_dataset","golden_dataset"], artifact_dir):
    DATA_PATH = ROOT_DIR / "data" / "evaluation"

    if artifact_type == "eval_dataset":

        artifact_path = (DATA_PATH / "eval_dataset" /param_config.evaluation_dataset.evaluation_dataset_filename).as_posix() + ".json"
        return (artifact_path,artifact_dir)

    elif artifact_type == "golden_dataset":

         artifact_path = (DATA_PATH / "goldens" /param_config.golden_dataset.golden_dataset_filename).as_posix() + ".json"
         return (artifact_path,artifact_dir)

def return_code_files():
    code_file_path = ROOT_DIR / "src"
    app_code_path = code_file_path / "app" / "rag_workflow.py"
    clients_code_path = code_file_path / "app" / "clients.py"
    vector_store_code_path = code_file_path / "app" / "vector_store.py"
    eval_data_path = code_file_path  / "data" / "generate_eval_dataset.py"
    golden_data_path = code_file_path / "data" / "generate_goldens.py"
    evaluation_path = code_file_path / "evals" / "application_evals"  / "evaluate_rag_app.py"

    return [file.as_posix() for file in [app_code_path,eval_data_path,golden_data_path,evaluation_path]]

if __name__ == "__main__":
    # set dagshub

    dagshub.init(repo_owner='sharma9014', repo_name='LLM_ops', mlflow=True)

    # set tracking uri

    mlflow.set_tracking_uri("https://dagshub.com/sharma9014/LLM_ops.mlflow")

    # set experiment name

    mlflow.set_experiment("LLMOps-app")

    # ------ do the logging -----
with mlflow.start_run() as run:
    # get all params

    all_params = param_config.model_dump()
    flattened_params = flatten_params(param_dict=all_params)

    mlflow.log_params(flattened_params)

    # Generate evaluation dataset
    generate_eval_dataset()

    # run the eval pipeline
    evaluate_rag_app()

    # paths for file

    result_dir = ROOT_DIR / "report" / "evaluation_results"
    report_dir = ROOT_DIR / "report" / "evaluation_report"

    print(f"resulted dir is path :  {result_dir}")

    # get the latest files after eval pipeline
    latest_results_filename = get_latest_results(result_dir, "*.json")
    latest_report_filename = get_latest_results(report_dir, "*.md")

    results_file = (result_dir / latest_results_filename).with_suffix(".json").as_posix()
    report_file = (report_dir / latest_report_filename).with_suffix(".md").as_posix()
    
    # log the evaluation results
    mlflow.log_artifact(results_file, "results")
    mlflow.log_artifact(report_file, "reports")

    #log the metrics

    metrics = get_metrics_from_results(results_file)
    mlflow.log_metrics(metrics)

    # log the system prompt
    system_prompt = import_system_prompt(label=param_config.rag_app.prompt_label)
    mlflow.log_text(system_prompt,artifact_file="system_prompt.txt")

    #log the dataset
    eval_dataset_artifact = load_artifact_name(artifact_type="eval_dataset",
                                               artifact_dir="eval_dataset")

    golden_dataset_artifact = load_artifact_name(artifact_type="golden_dataset",
                                                 artifact_dir="golden_dataset")

    mlflow.log_artifact(golden_dataset_artifact[0],golden_dataset_artifact[1])
    mlflow.log_artifact(eval_dataset_artifact[0],eval_dataset_artifact[1])

    #log code files

    code_files = return_code_files()

    for code_file in code_files:
        mlflow.log_artifact(code_file,"code")

    # set tags
    mlflow.set_tag("phase","noise_threshold")

    #mlflow.set_tag("stage","challenger")

    # track run id
    run_id = run.info.run_id
    run_name = run.info.run_name

    # save in JSON file
    log_run_info(run_name=run_name,run_id=run_id)