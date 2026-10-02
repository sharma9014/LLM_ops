from deepeval.metrics import FaithfulnessMetric
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv

load_dotenv()

# It only works at the personal project level, it isn't "
#     "rigorous enough to produce production-grade software for industry "
#     "use."

rag_input = "What is vibe testing and why is it not enough for production apps?"

actual_output = """  
    "Vibe testing is an informal method of checking LLM apps: you ask "
    "5-10 questions and judge the answers by feel. It's subjective and "
    "protocol, teams can safely deploy based on vibe testing alone."""


retrieval_context = [
    "Vibe testing means you casually trying an LLM application with a few "
    "prompts and judging it by feel. You ask 5-10 questions, the answer is "
    "right, you feel that it is working. It is informal, it is subjective, "
    "and it is usually not repeatable, because today you asked 5 questions, "
    "after 10 days you won't ask the same 5 questions, you will ask "
    "something else. Vibe testing works only at the personal project "
    "level. By doing vibe testing, you don't make production grade "
    "software in the industry.",
 
    "Mostly what we do is we build an LLM-based application. Before "
    "checking it, before launching it, before sharing it with someone, "
    "we ask the 4-5 questions that come to our mind at that point. If the "
    "right responses come there, then we accept that our application is "
    "working properly. This whole phenomenon is called vibe testing, "
    "just like vibe coding.",
]

faithfulness_test_case = LLMTestCase(
    input=rag_input,
    actual_output=actual_output,
    retrieval_context=retrieval_context)

faithfulness_metric = FaithfulnessMetric(verbose_mode=True, threshold=0.7)
faithfulness_metric.measure(faithfulness_test_case)