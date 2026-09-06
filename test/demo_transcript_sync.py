import os
import requests

from dotenv import load_dotenv

load_dotenv()

BASE_URL = "http://127.0.0.1:8000"
HEADERS = {"x-admin-key": os.environ.get("ADMIN_API_KEY")}

def get_chunk_count() -> int:
    response = requests.get(f"{BASE_URL}/internal/vector-store/chunks/count", headers=HEADERS)
    response.raise_for_status()
    return response.json()["chunk_count"]

def demo_transcript_sync() -> None:
    before_count = get_chunk_count()
    print(f"Chunks in vector store before sync: {before_count}")

    response = requests.post(
        f"{BASE_URL}/internal/vector-store/transcripts/sync", headers=HEADERS
    )
    response.raise_for_status()
    stats = response.json()

    print("\nSync results:")
    print(f"  files_scanned  : {stats['files_scanned']}")
    print(f"  files_ingested : {stats['files_ingested']}")
    print(f"  chunks_added   : {stats['chunks_added']}")
    print(f"  skipped_files  : {stats['skipped_files']}")

    after_count = get_chunk_count()
    print(f"\nChunks in vector store after sync: {after_count}")
    print(f"Net new chunks added: {after_count - before_count}")


if __name__ == "__main__":
    demo_transcript_sync()