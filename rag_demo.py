from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
import os

print("Loading documents...")
# 1. Load documents
docs = []
docs_dir = "docs"
if not os.path.exists(docs_dir):
    print(f"Error: '{docs_dir}' directory not found!")
    print("Please create a 'docs' folder and add some text files to it.")
    exit(1)

for filename in os.listdir(docs_dir):
    filepath = os.path.join(docs_dir, filename)
    if os.path.isfile(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
            docs.append(content)
            print(f"  Loaded: {filename}")

if not docs:
    print("No documents found in the 'docs' folder!")
    exit(1)

print(f"\nTotal documents loaded: {len(docs)}")

print("\nLoading embedding model (this may take a minute on first run)...")
# 2. Create embeddings
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
print("✓ Embedding model loaded!")

print("\nBuilding vector store...")
# 3. Build FAISS vector store
vector_store = FAISS.from_texts(docs, embeddings)
print("✓ Vector store ready!")

print("\nConnecting to Ollama...")
# 4. Setup LLM
llm = Ollama(model="llama3.2")
print("✓ Connected to Ollama!")

# 5. Simple retrieval and generation
print("\n" + "="*50)
query = input("Ask a question about your documents: ")
print("="*50)

print("\nSearching documents...")
retrieved_docs = vector_store.similarity_search(query, k=2)

print("\nGenerating answer...")
context = "\n\n".join([doc.page_content for doc in retrieved_docs])
prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {query}

Answer:"""

answer = llm.invoke(prompt)
print("\nAnswer:", answer)