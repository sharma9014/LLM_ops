from deepeval.dataset.dataset import EvaluationDataset
from deepeval.test_case.llm_test_case import LLMTestCase
from pathlib import Path
from app.RAG_Workflow import graph
from dotenv import load_dotenv
from config.config_validator import param_config

# load evaluation dataset params
evaluation_dataset_params = param_config.evaluation_dataset
golden_dataset_params = param_config.golden_dataset

load_dotenv()

def generate_eval_dataset():
    ROOT_DIR = Path(__file__).resolve().parent.parent.parent
    GOLDENS_DATASET_DIR = ROOT_DIR / "data" / "golden-dataset"
    EVAL_DATASET_DIR = ROOT_DIR / "data" / "eval-dataset"

    EVAL_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # load 
    golden_dataset = EvaluationDataset()
    file = (GOLDENS_DATASET_DIR / golden_dataset_params.golden_dataset_filename).with_suffix(".json")
    golden_dataset.add_goldens_from_json_file(file_path=file)

    evaluation_dataset = EvaluationDataset()

    for index, golden in enumerate(golden_dataset.goldens,1):
        final_state = graph.invoke({"query": golden.input})
        print(f"response is: {final_state.get('response')} and retrived doc list is: {final_state.get('retrived_docs')}")
        test_case = LLMTestCase(
            input=golden.input,
            actual_output=final_state.get("response"),
            expected_output=golden.expected_output,
            retrieval_context=[doc.page_content for doc in final_state.get("retrived_docs")])

        evaluation_dataset.add_test_case(test_case)


    evaluation_dataset.save_as(file_type="json",
                               directory=EVAL_DATASET_DIR.as_posix(),
                               file_name=evaluation_dataset_params.evaluation_dataset_filename,
                               include_test_cases=True)

if __name__ == "__main__":
    print("Generating Evaluation Dataset...")
    generate_eval_dataset()

    