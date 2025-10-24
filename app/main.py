from pypdf import PdfReader
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from fastapi import FastAPI
from langchain_google_genai import GoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()
google_API_Key = os.getenv("Google_API_KEY")

apiClient = FastAPI()



def load_toDB(file):
    reader = PyPDFLoader(file)
    documents = reader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    print(f"Loaded {len(documents)} documents")
    print(f"Split into {len(chunks)} chunks")
    print(f"Using embedding model: {embeddings.model_name}")

    faisetore = FAISS.from_documents(chunks, embeddings)
    faisetore.save_local("faiss_index")
    print("FAISS index created and saved locally as 'faiss_index'")
    
def find_index(query:str):
    embedings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-miniLM-L6-v2")
    faisestore = FAISS.load_local("faiss_index", embedings, allow_dangerous_deserialization=True)
    docs = faisestore.similarity_search(query, k=1)
    return docs

def gemerate_response(query, items):
    llm = GoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_API_Key)
    context = "\n".join([item.page_content for item in items])
    prompt = f"Answer the question based on the context below:\n\nContext: {context}\n\nQuestion: {query}\n\nAnswer:"
    response = llm.invoke(prompt)
    return response

@apiClient.get("/get_content/{query}")
def get_content(query: str):
    items = find_index(query)
    final_response = gemerate_response(query, items)
    return {"response": final_response}

@apiClient.get("/load_file/{file}")
def load_file(file: str):
    load_toDB(file)
    return {"status": "File loaded and indexed successfully"}

# file = "hp.pdf"

# items = find_index("How to setup live view")

# print(*items, sep='\n')

#uvicorn.run(apiClient, host="localhost", port=8002)