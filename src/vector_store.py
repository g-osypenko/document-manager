import os
import shutil
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from src.config import DATA_PATH, CHROMA_PATH, CHUNK_SIZE, CHUNK_OVERLAP
from src.models import get_embedding_model

def get_vectorstore():
    """Підключається до існуючої бази, якщо вона є"""
    if not os.path.exists(CHROMA_PATH):
        return None
    
    embedding_function = get_embedding_model()
    return Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)

def create_vectorstore_from_docs():
    """Перестворює базу даних з нуля на основі файлів у папці data/"""
    
    # 1. Перевірка наявності даних
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
        return None, "Папка data була створена. Додайте туди PDF файли."
        
    loader = PyPDFDirectoryLoader(DATA_PATH)
    docs = loader.load()
    
    if not docs:
        return None, "У папці data немає PDF файлів."

    # 2. Очищення старої бази (щоб не було дублікатів)
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # 3. Обробка тексту
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, 
        chunk_overlap=CHUNK_OVERLAP
    )
    chunks = text_splitter.split_documents(docs)

    # 4. Створення нової бази
    embedding_function = get_embedding_model()
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embedding_function, 
        persist_directory=CHROMA_PATH
    )
    
    return vectorstore, f"Успішно оброблено {len(docs)} документів та створено {len(chunks)} векторів."