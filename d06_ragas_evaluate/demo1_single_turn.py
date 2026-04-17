import os
from ragas import SingleTurnSample
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_ollama import OllamaLLM
from ragas import evaluate
from datasets import Dataset

file_ollama_key = "../data/ollama_api_key_file.txt"
API_KEY = open(file_ollama_key).read()
headers = {"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"} # only needed for remote model
BASE_URL_REMOTE_MODEL = "https://ollama.com"
BASE_URL_LOCAL_MODEL = "http://localhost:11434" # make sure to run locally installed ollama and required model is pulled
EMBEDDING_MODEL = "nomic-embed-text"
GENERAL_MODEL = "gpt-oss:120b-cloud"
os.environ["OLLAMA_HOST"] = BASE_URL_LOCAL_MODEL
os.environ["OLLAMA_API_KEY"] = API_KEY
os.environ["OPENAI_API_KEY"] = "not-used"
ollama_llm = OllamaLLM(model=GENERAL_MODEL, base_url=BASE_URL_REMOTE_MODEL)

# Define a single test case
sample = SingleTurnSample(
    user_input="What is Ragas?",
    retrieved_contexts=["Ragas is a framework for evaluating RAG pipelines."],
    response="Ragas is an evaluation tool for RAG.",
    reference="Ragas is a framework designed to help evaluate RAG pipelines."
)

# Wrap your sample into a HuggingFace Dataset
data_samples = {
    "question": [sample.user_input],
    "answer": [sample.response],
    "contexts": [sample.retrieved_contexts],
    "reference": [sample.reference],
}
dataset = Dataset.from_dict(data_samples)

# Evaluate
# result = evaluate(dataset=dataset, metrics=[faithfulness], llm=ollama_llm)
result = evaluate(dataset=dataset,
                  metrics=[faithfulness, answer_relevancy,                    context_recall],
                  llm=ollama_llm)
# result = evaluate(dataset=dataset,
#                 metrics=[faithfulness,
#                 answer_relevancy, context_precision, context_recall],
#                 llm=ollama_llm)


for key, value in result.scores[0].items():
	print(f"{key}: {value}")


