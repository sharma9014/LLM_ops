from pathlib import Path
from logging import getLogger, StreamHandler, Formatter, INFO

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from config.config_validator import param_config

load_dotenv()

app_params = param_config.rag_app

llm = ChatOpenAI(model=app_params.llm,temperature=0)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# Logging

logger = getLogger(name="Rag app")
handler = StreamHandler()
logger.addHandler(handler)
logger.setLevel(INFO)
formatter = Formatter(fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
handler.setFormatter(fmt=formatter)
