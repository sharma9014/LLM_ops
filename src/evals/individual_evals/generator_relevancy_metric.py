from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case.llm_test_case import LLMTestCase
from dotenv import load_dotenv

load_dotenv()

#  "In practice, vibe testing works like this: before launching an LLM "
#     "application, someone informally asks 4-5 questions they think of "
#     "at that moment. If the responses seem right, they conclude the app "
#     "is working. It's not planned or systematic, it's just a quick "
#     "gut-check."

rag_input =  "How is vibe testing usually done in practice?"

actual_ouput = """
    "Let me tell you about the history of software testing in general. "
    "Automated testing began in the 1980s alongside the rise of unit "
    "testing frameworks. Companies like IBM were early pioneers of "
    "formal QA processes. Over the following decades, testing practices "
    "evolved through waves of agile methodology, DevOps, and continuous "
    "integration pipelines, which now dominate modern software "
    "engineering organizations worldwide."""

answer_relevancy_test_case = LLMTestCase(
    input=rag_input,
    actual_output=actual_ouput)

relevancy_metric = AnswerRelevancyMetric(verbose_mode=True, threshold=0.7)

relevancy_metric.measure(answer_relevancy_test_case)