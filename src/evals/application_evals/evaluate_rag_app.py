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

# define the custom metrics
answer_correctness = GEval(
    name="answer correctness",  # unchanged — feeds MLflow / thresholds.json keys
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.RETRIEVAL_CONTEXT,
    ],
    evaluation_steps=[
        "Identify the PRIMARY thing 'Input' asks for (its central question), separately "
        "from any secondary elaboration it invites.",
        "Build the list of 'key facts': claims in 'Expected Output' that answer 'Input' AND "
        "for which you can point to a specific supporting sentence in 'Retrieval Context'. "
        "If you cannot locate a supporting sentence in 'Retrieval Context' for a claim in "
        "'Expected Output', it is NOT a key fact: the system could not have known it, so "
        "its absence from 'Actual Output' — including an explicit 'I don't know' or 'the "
        "context does not say' about it — is never an omission or an error and must not "
        "lower the score.",
        "'Retrieval Context' outranks 'Expected Output' as the standard for the primary "
        "answer. If 'Expected Output' frames the central cause / mechanism / answer in a "
        "way that 'Retrieval Context' does not actually support, judge 'Actual Output' "
        "against the retrieval-supported framing instead. An 'Actual Output' statement "
        "that is faithful to 'Retrieval Context' but conflicts only with an unsupported "
        "generalisation in 'Expected Output' is at most a minor secondary imprecision "
        "(7-8 band), never a contradiction.",
        "For each key fact, check whether 'Actual Output' conveys it, contradicts it "
        "(opposite claim, wrong name or number, reversed cause and effect), or omits it.",
        "Judge contradictions against BOTH 'Expected Output' and 'Retrieval Context'. If "
        "'Actual Output' diverges from a nuance in 'Expected Output' but stays consistent "
        "with 'Retrieval Context', that is NOT a contradiction and must not lower the "
        "score.",
        "Extra claims in 'Actual Output' that go beyond 'Expected Output' count against it "
        "ONLY if they contradict 'Retrieval Context' or 'Expected Output', or are clearly "
        "false. Extra detail that is grounded in 'Retrieval Context', OR merely plausible "
        "and uncontradicted, is NOT an error: it must not lower the score and must not cap "
        "it below the top band, no matter how much of it there is or how loosely grounded "
        "it is.",
        "Do not penalise differences in wording, ordering, formatting, length, or "
        "structure (prose vs JSON vs bullets).",
        "Rank issues by severity: contradicting a key fact is most serious; failing to "
        "convey a key fact that answers the PRIMARY question is next; omitting or slightly "
        "misstating a secondary retrieval-supported detail is minor and belongs in the "
        "7-8 band, not lower; extra detail and anything not supported by 'Retrieval "
        "Context' are not issues at all.",
        "Pick the rubric band for the most severe real issue found; within that band, "
        "score at the top when the rest of the answer is accurate.",
    ],
    rubric=[
        Rubric(score_range=(0, 3), expected_outcome="The main claim is absent or contradicted, OR 'Actual Output' contradicts a key fact (one you can point to in 'Retrieval Context') on a topic 'Input' directly asks about, OR several key facts are wrong."),
        Rubric(score_range=(4, 6), expected_outcome="Every key fact 'Actual Output' addresses is correct, but it fails to convey a key fact that answers the PRIMARY question of 'Input' and that 'Retrieval Context' supports, OR an added claim directly contradicts 'Retrieval Context'."),
        Rubric(score_range=(7, 8), expected_outcome="Every key fact answering the primary question is conveyed correctly and nothing contradicts 'Retrieval Context'; at most one secondary retrieval-supported detail is missing or slightly imprecise, OR one statement is faithful to 'Retrieval Context' but conflicts with an unsupported generalisation in 'Expected Output'."),
        Rubric(score_range=(9, 10), expected_outcome="Every key fact that 'Input' primarily asks for and that 'Retrieval Context' supports is conveyed correctly, with no contradiction of 'Expected Output' or 'Retrieval Context' and no clearly false statement. Wording, length, format, and any amount of extra grounded or plausible-uncontradicted detail may differ freely. A claim in 'Expected Output' with no locatable support in 'Retrieval Context' is not required; its absence, or an explicit 'not covered' about it, does not lower the score. Loosely-grounded-but-uncontradicted additions also stay in this band."),
    ],
    model=model
)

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
               answer_correctness]

    evaluate(test_cases=test_case, 
             metrics=metrics, 
             async_config=config, 
             display_config=display_config)

if __name__ == "__main__":
    print("Evaluating RAG App...")
    evaluate_rag_app()