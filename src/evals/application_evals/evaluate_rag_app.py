from deepeval.metrics import (
    ContextualRelevancyMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    GEval
)

from deepeval.test_case.llm_test_case import SingleTurnParams
from deepeval.evaluate import evaluate
from deepeval.metrics.g_eval import Rubric
from deepeval.dataset.dataset import EvaluationDataset
from dotenv import load_dotenv
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from pathlib import Path

from config.config_validator import param_config

# load the evaluation params
evaluation_params = param_config.evaluation
async_params = evaluation_params.async_config
display_params = evaluation_params.display_config
evaluation_dataset_params = param_config.evaluation_dataset

load_dotenv()

model = evaluation_params.judge_llm

contextual_relevance = ContextualRelevancyMetric(verbose_mode=True,model=model)
contextual_recall = ContextualRecallMetric(verbose_mode=True,model=model)
contextual_precision = ContextualPrecisionMetric(verbose_mode=True,model=model)
faithfulness = FaithfulnessMetric(verbose_mode=True,model=model)
relevancy = AnswerRelevancyMetric(verbose_mode=True,model=model)

correctness = GEval(name="Correctness",
                    evaluation_params=[SingleTurnParams.EXPECTED_OUTPUT,SingleTurnParams.ACTUAL_OUTPUT],
                    criteria="Correctness measures the degree to which the model's output aligns with the expected output. It evaluates whether the generated response is factually accurate, logically consistent, and contextually appropriate based on the provided input and retrieval context. A correct response should accurately address the query, provide relevant information, and maintain coherence with the expected answer.",
                    rubric=[Rubric(score_range=(0,5),expected_outcome="Completely incorrect or irrelevant response"),
                            Rubric(score_range=(6,9),expected_outcome="Answer is mostly correct but has minor differences"),
                            Rubric(score_range=(10,10),expected_outcome="Answer is completely correct and comprehensive")],
                            model=model,
                            verbose_mode=True)

def evaluate_rag_app():
    ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
    EVAL_DATASET_DIR = (ROOT_DIR / "data" / "evaluation" /"eval_dataset" / evaluation_dataset_params.evaluation_dataset_filename).with_suffix(".json")
    evaluation_dataset = EvaluationDataset()
    evaluation_dataset.add_test_cases_from_json_file(
            file_path=EVAL_DATASET_DIR,
            input_key_name="input",
            actual_output_key_name="actual_output",
            expected_output_key_name="expected_output",
            retrieval_context_key_name="retrieval_context")

    test_case = evaluation_dataset.test_cases

    config = AsyncConfig(throttle_value=3,
                         max_concurrent=5)
    display_config = DisplayConfig(results_folder=(ROOT_DIR / "report" / display_params.results_folder).as_posix(),
                                   file_type="md",
                                   file_output_dir = (ROOT_DIR / "report"  / display_params.report_dir).as_posix())

    metrics = [contextual_relevance, 
               contextual_recall, 
               contextual_precision, 
               faithfulness, 
               relevancy, 
               correctness]

    evaluate(test_cases=test_case, 
             metrics=metrics, 
             async_config=config, 
             display_config=display_config)

if __name__ == "__main__":
    print("Evaluating RAG App...")
    evaluate_rag_app()