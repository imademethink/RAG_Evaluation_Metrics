# RAG Evaluation Metrics

<img width="1536" height="1024" alt="Thumbnail" src="https://github.com/user-attachments/assets/828175a6-c41d-41be-bacc-0cf16484997e" />

# YouTube video with detailed explaination and demo https://youtu.be/5quhwvkYs30

# MRR - Mean Reciprocal Rank

It is a critical metric used to evaluate the Retriever component. It specifically measures how well the system ranks the first relevant document in its list of search results.

# NDCG - Normalized Discounted Cumulative Gain

It is a "gold-standard" metric for evaluating the retrieval component of a Retrieval-Augmented Generation (RAG) system. It measures how effectively the system ranks relevant information—essential because RAG performance drops if the LLM cannot find the most important context at the very top of the retrieved results.

# Precision @ k

It measures the accuracy of the top results by determining what fraction of the first k retrieved documents are actually relevant to the user's query.

# Recall @ k

It measures the proportion of relevant documents successfully found in the top  results compared to the total number of relevant documents available in the dataset.

# BLEU (Bilingual Evaluation Understudy)

It was originally built for machine translation, it is a common "baseline" metric for evaluating the Generation component of a RAG pipeline.

# ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

It is a set of metrics primarily used in RAG to evaluate the quality of generated answers by comparing them to one or more human-written reference answers. 


