import os
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from tqdm import tqdm

from dotenv import load_dotenv
load_dotenv()


VECTORSTORE_PATH="./data/vectorstore"

def load_text_file(file_path:str):
    loader=TextLoader(file_path=file_path, encoding='utf-8')
    docs=loader.load()
    return docs

def chunk_documents(docs,chunk_size=1000,chunk_overlap=200):
    splitter=RecursiveCharacterTextSplitter(chunk_size=chunk_size,chunk_overlap=chunk_overlap)
    split_docs=splitter.split_documents(docs)
    return split_docs

def built_vectorstore(docs,persist_path=VECTORSTORE_PATH):
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
    print(f"Creating FAISS vectorstore at {persist_path} ...")
    vectorstore=FAISS.from_documents(documents=docs, embedding=embeddings)
    vectorstore.save_local(persist_path)
    print(f"Creating FAISS vectorstore at {persist_path} ...")
    return vectorstore

def load_vectorstore(persist_path=VECTORSTORE_PATH):
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small")
    print(f"Loading FAISS vectorstore from {persist_path} ...")
    # If the persisted FAISS index is missing, try to build it from local text files.
    index_file = os.path.join(persist_path, "index.faiss")
    if not os.path.exists(index_file):
        print("Persisted FAISS index not found. Attempting to build from source documents in ./data ...")
        # gather .txt files from the data directory
        data_dir = os.path.dirname(persist_path) or "./data"
        data_dir = os.path.join(data_dir, '..') if data_dir.endswith('vectorstore') else data_dir
        data_dir = os.path.abspath("./data")
        docs = []
        for fname in os.listdir(data_dir):
            if fname.lower().endswith('.txt'):
                docs.extend(load_text_file(os.path.join(data_dir, fname)))
        if not docs:
            raise FileNotFoundError("No source documents found in ./data to build the vectorstore. Add .txt files and retry.")

        split_docs = chunk_documents(docs)
        return built_vectorstore(split_docs, persist_path=persist_path)

    # The FAISS store was saved using pickle; rely on local, trusted data and
    # allow deserialization explicitly. Do NOT enable this flag for untrusted sources.
    return FAISS.load_local(persist_path, embeddings, allow_dangerous_deserialization=True)

def get_retriever(vectorstore, k=4):
    return vectorstore.as_retriever(search_kwargs={"k": k})
