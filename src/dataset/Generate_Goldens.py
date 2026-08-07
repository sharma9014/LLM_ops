from deepeval.synthesizer.synthesizer import Synthesizer
from deepeval.synthesizer.config import EvolutionConfig, FiltrationConfig, ContextConstructionConfig
from deepeval.synthesizer.types import Evolution
from pathlib import Path
from deepeval.models import OpenRouterModel
import os
from dotenv import load_dotenv

load_dotenv()

def generate_golden_dataset():
    print("running")
    REPO_ROOT = Path(__file__).resolve().parent.parent.parent
    PROCESSED_TRANSCRIPTS_DIR = REPO_ROOT / "data" / "processed"
    GOLDEN_DATASET_DIR = REPO_ROOT / "data" / "golden-dataset"

    GOLDEN_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    def get_document_paths(dir_path:Path | str):
        path = Path(dir_path)
        return [file.as_posix() for file in path.glob("*.txt") if file.is_file()]

    filtration_config = FiltrationConfig(
        synthetic_input_quality_threshold=0.6,
        max_quality_retries=2,
        critic_model="gpt-5-mini",
    )

    evolution_config = EvolutionConfig(
        num_evolutions=2,
        evolutions={
            Evolution.MULTICONTEXT: 0.1,
            Evolution.CONCRETIZING: 0.3,
            Evolution.CONSTRAINED: 0.4,
            Evolution.COMPARATIVE: 0.2
        }
    )

    context_construction_config = ContextConstructionConfig(
        critic_model="gpt-5.4-mini",
        max_contexts_per_document=1,
        context_quality_threshold=0.7,
        max_retries=2,
        chunk_size=300,
        chunk_overlap=30)

    synthesizer = Synthesizer(model="gpt-5.4-mini",
                              filtration_config=filtration_config,
                              evolution_config=evolution_config)

    goldens = synthesizer.generate_goldens_from_docs(
        document_paths=get_document_paths(PROCESSED_TRANSCRIPTS_DIR),
        max_goldens_per_context=1, 
        context_construction_config=context_construction_config)

    synthesizer.save_as(file_type="json", 
                        directory= GOLDEN_DATASET_DIR.as_posix(), 
                        file_name="golden_dataset_final")

if __name__ == "__main__":
    print("Generating Golden Dataset...")
    generate_golden_dataset()