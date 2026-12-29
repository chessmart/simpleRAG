import ollama
from pinecone import Pinecone, ServerlessSpec
import os

from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

# Load database from Pinecone
load_dotenv("config/.env")
PINECONE_API_KEY = os.getenv(key = "PINECONE_API_KEY")

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index("real-index")

# VECTOR_DB = []

# cosine similarity formula: cos(theta) = (a * b)/(||a|| * ||b||)

def cosine_similarity(a, b):
  dot_product = sum([x * y for x, y in zip(a, b)])
  norm_a = sum([x ** 2 for x in a]) ** 0.5
  norm_b = sum([x ** 2 for x in b]) ** 0.5
  return dot_product / (norm_a * norm_b)

def retrieve(query, top_n=3):
   query_embedding = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]
   # temporary list to store (chunk, similarity) pairs
   results = index.query(vector=query_embedding, top_k=top_n, include_metadata =True)
   return results['matches']  # return the top N most relevant chunks

def reranker(query, retrieved_chunks):
    """
    Rerank the retrieved chunks based on their relevance to the query using a cross-encoder model.
    
    Args:
        query (str): The input query.
        retrieved_chunks (list): A list of retrieved chunks with their embeddings and metadata.
        
    Returns:
        list: A list of reranked chunks based on their relevance to the query.
    """
    cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device = 'cpu')

    # Prepare input
    encoder_pairs = [[query, chunk["metadata"]["text"]] for chunk in retrieved_chunks]
    preds = cross_encoder.predict(encoder_pairs, 
                             show_progress_bar = True, 
                             device = "cpu", 
                             convert_to_numpy = True)
    for i in range(len(encoder_pairs)):
       retrieved_chunks[i]["metadata"]["reranked_score"] = preds[i]

    retrieved_chunks = sorted(retrieved_chunks, 
                              key = lambda x : x["metadata"]["reranked_score"], 
                              reverse = True)
    
    return retrieved_chunks

# GENERATION PHASE

input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)
retrieved_knowledge = reranker(input_query, retrieved_knowledge)

instruction_prompt = f'''You are a helpful chatbot.
Use only the following pieces of context to answer the question. Don't make up any new information:
{'\n'.join([f' - {chunk["metadata"]["text"]}' for chunk in retrieved_knowledge])}
'''

stream = ollama.chat(
  model=LANGUAGE_MODEL,
  messages=[
    {'role': 'system', 'content': instruction_prompt},
    {'role': 'user', 'content': input_query},
  ],
  stream=True,
)

# print the response from the chatbot in real-time
print('Chatbot response:')
for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)

# TODO: add reranking cross encoder
# TODO: add BM25 retrieval step
# TODO: investigate what chunking strategy is being used, and what to switch to
# TODO: create a recipe chunker tailored to how recipes appear online