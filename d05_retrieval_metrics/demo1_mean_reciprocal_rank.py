import os
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.schema import Document
import numpy as np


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
embedding_model = LangchainEmbeddingsWrapper(OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=BASE_URL_LOCAL_MODEL))


# Step 1: Knowledge Base
docs = [
    Document(page_content="William Shakespeare wrote Hamlet."),
    Document(page_content="Albert Einstein developed the theory of relativity."),
    Document(page_content="Python is a popular programming language for data science."),
    Document(page_content="The capital of France is Paris."),
]

text_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0)
split_docs = text_splitter.split_documents(docs)

# Step 2: Embeddings + Vector Store
vectorstore = FAISS.from_documents(split_docs, embedding_model)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 3})

# Step 3: Queries with Ground Truth
queries = [
    {"query": "Who wrote Hamlet?", "answer": "Shakespeare"},
    {"query": "What is the capital of France?", "answer": "Paris"},
    {"query": "Who developed the theory of relativity?", "answer": "Einstein"},
]

# Step 4: Reciprocal Rank + MRR
def reciprocal_rank(retrieved_docs, ground_truth):
    for idx, doc in enumerate(retrieved_docs, start=1):
        if ground_truth.lower() in doc.page_content.lower():
            return 1.0 / idx
    return 0.0

def mean_reciprocal_rank(queries, retriever):
    rr_scores = []
    for q in queries:
        retrieved_docs = retriever.get_relevant_documents(q["query"])
        rr = reciprocal_rank(retrieved_docs, q["answer"])
        rr_scores.append(rr)
        print(f"Query: {q['query']}\nRetrieved: {[d.page_content for d in retrieved_docs]}\nRR = {rr}\n")
    return np.mean(rr_scores)

# Step 5: Run Evaluation
mrr_score = mean_reciprocal_rank(queries, retriever)
print(f"\nFinal Mean Reciprocal Rank (MRR): {mrr_score:.4f}")
