from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from pathlib import Path
from deepeval.models import OpenRouterModel
import os
from dotenv import load_dotenv
from config.config_validator import param_config

# load golden dataset params
golden_params = param_config.golden_dataset

load_dotenv()

def generate_golden_dataset():
    print("running")
    REPO_ROOT = Path(__file__).resolve().parent.parent.parent
    PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
    GOLDEN_DATASET_DIR = REPO_ROOT / "data" / "evaluation" / "goldens"

    GOLDEN_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    def get_document_paths(dir_path:Path | str):
        path = Path(dir_path)
        return [file.as_posix() for file in path.glob("*.txt") if file.is_file()]

    filtration_param = golden_params.filtration_config

    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=filtration_param.filtration_threshold,
        max_quality_retries=filtration_param.max_quality_retries,
        critic_model=filtration_param.filtration_critic_model,
    )

    evolution_param = golden_params.evolution_config 

    evolution_config = EvolutionConfig(
        num_evolutions=2,
        evolutions={
            Evolution.MULTICONTEXT: evolution_param.evolutions["multicontext"],
            Evolution.CONCRETIZING: evolution_param.evolutions["concretizing"],
            Evolution.CONSTRAINED: evolution_param.evolutions["constrained"],
            Evolution.COMPARATIVE: evolution_param.evolutions["comparative"]
        }
    )

    context_construction_param = golden_params.context_construction_config

    context_construction_config = ContextConstructionConfig(
        critic_model="gpt-5.4-mini",
        max_contexts_per_document=context_construction_param.max_contexts_per_document,
        context_quality_threshold=context_construction_param.context_threshold,
        max_retries=context_construction_param.max_context_retries,
        chunk_size=context_construction_param.context_chunk_size,
        chunk_overlap=context_construction_param.context_chunk_overlap)

    synthesizer = Synthesizer(model=golden_params.dataset_model,
                              filtration_config=filtration_config,
                              evolution_config=evolution_config)

    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=get_document_paths(PROCESSED_TRANSCRIPTS_DIR),
        max_goldens_per_context=golden_params.max_goldens_per_context, 
        context_construction_config=context_construction_config)

    synthesizer.save_as(file_type="json", 
                        directory= GOLDEN_DATASET_DIR.as_posix(), 
                        file_name=golden_params.golden_dataset_filename)

if __name__ == "__main__":
    print("Generating Golden Dataset...")
    generate_golden_dataset()