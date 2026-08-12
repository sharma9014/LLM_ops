from DataSet.generate_eval_dataset import generate_eval_dataset
from app.Application_evaluation.evaluate_rag_app import evaluate_rag_app
from dotenv import load_dotenv
from config.config_validator import param_config
from pathlib import Path
import json
from langfuse import get_client
from typing import Literal
import mlflow

load_dotenv()

ROOT_DIR = Path(__file__).parent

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

def get_latest_result(path: Path | str):
    files = path.glob("*json")
    filenames = []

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

def load_artifact_name(artifact_type: Literal["eval-dataset","golden-dataset"], artifact_dir):
    DATA_PATH = ROOT_DIR / "data"

    if artifact_type == "eval-dataset":

        artifact_path = (DATA_PATH / "eval-dataset" /param_config.evaluation_dataset.evaluation_dataset_filename).as_posix() + ".json"
        return (artifact_path,artifact_dir)

    elif artifact_type == "golden-dataset":

         artifact_path = (DATA_PATH / "golden-dataset" /param_config.golden_dataset.golden_dataset_filename).as_posix() + ".json"
         return (artifact_path,artifact_dir)

def return_code_files():
    code_file_path = ROOT_DIR / "src"
    app_code_path = code_file_path / "app" / "rag_workflow.py"
    eval_data_path = code_file_path / "app" / "DataSet" / "generate_eval_dataset.py"
    golden_data_path = code_file_path / "app" / "DataSet" / "Generate_Goldens.py"
    evaluation_path = code_file_path / "app" / "Application_evaluation" / "evaluate_rag_app.py"

    return [file.as_posix() for file in [app_code_path,eval_data_path,golden_data_path,evaluation_path]]

if __name__ == "__main__":
    # set tracking uri

    mlflow.set_tracking_uri("http://127.0.0.1:5000")

    # set experiment name

    mlflow.set_experiment("rag-app")

    # ------ do the logging -----

    # get all params

    all_params = param_config.model_dump()
    flattened_params = flatten_params(param_dict=all_params)

    mlflow.log_params(flattened_params)

    # Generate evaluation dataset
    generate_eval_dataset()

    # run the eval pipeline
    evaluate_rag_app()

    # paths for file

    result_dir = ROOT_DIR / "report" / "evaluation_result"
    report_dir = ROOT_DIR / "report" / "evaluation_report"

    # get latest files after eval pipeline
    result_file = (result_dir / get_latest_result(result_dir)).as_posix() + ".json"
    report_file = (result_dir / get_latest_result(report_dir)).as_posix() + ".md"

    # log the result
    mlflow.log_artifact(report_file,"results")
    mlflow.log_artifact(result_file,"reports")

    #log the metrics

    metrics = get_metrics_from_results(report_file)
    mlflow.log_metric(metrics)

    # log the system prompt
    system_prompt = import_system_prompt(label=param_config.rag_app.prompt_label)
    mlflow.log_text(system_prompt,artifact_file="system_prompt.txt")

    #log the dataset
    eval_dataset_artifact = load_artifact_name(artifact_type="eval-dataset",
                                               artifact_dir="eval-dataset")

    golden_dataset_artifact = load_artifact_name(artifact_type="golden-dataset",
                                                 artifact_dir="golden-dataset")

    mlflow.log_artifact(golden_dataset_artifact[0],golden_dataset_artifact[1])
    mlflow.log_artifact(eval_dataset_artifact[0],eval_dataset_artifact[1])

    #log code files

    code_files = return_code_files()

    for code_file in code_files:
        mlflow.log_artifact(code_files,"code")


