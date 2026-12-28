import ollama
from pinecone import Pinecone, ServerlessSpec
import os

from dotenv import load_dotenv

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

# GENERATION PHASE

input_query = input('Ask me a question: ')
retrieved_knowledge = retrieve(input_query)

# print('Retrieved knowledge:')
# for chunk, similarity in retrieved_knowledge:
#   print(f' - (similarity: {similarity:.2f}) {chunk}')


print(retrieved_knowledge[0])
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