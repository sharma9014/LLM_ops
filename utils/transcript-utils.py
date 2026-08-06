from pathlib import Path
import re

TIMESTAMP_PATTERN = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s+-->\s+\d{2}:\d{2}:\d{2}\.\d{3}$")

def clean_transcript(transcript:str) -> str:
    cleaned_lines = []
    lines = transcript.splitlines()

    for line in lines:
        stripped = line.strip()

        if not stripped:
            continue
        if TIMESTAMP_PATTERN.match(stripped):
            continue
        cleaned_lines.append(stripped)

    return "\n".join(cleaned_lines)

def load_and_clean_transcripts(old_dir:Path | str,
                               new_dir:Path | str):
    old_path = Path(old_dir)
    new_path = Path(new_dir)

    new_path.mkdir(parents=True,exist_ok=True)

    transcripts_path = old_dir.glob(pattern = "*txt")

    for path in transcripts_path:
        file_content = path.read_text(encoding="utf-8")
        clean_content = clean_transcript(file_content)

        fileName = path.name

        output_path = new_path / fileName

        output_path.write_text(data=clean_content,
                               encoding="utf-8")
        

if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parent.parent
    load_and_clean_transcripts(old_dir=REPO_ROOT / "data" / "raw", 
                               new_dir= REPO_ROOT / "data" / "processed")
