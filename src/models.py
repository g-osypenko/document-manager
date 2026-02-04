from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from src.config import MODEL_LLM_NAME, MODEL_EMBEDDING_NAME

def get_embedding_model():
    print(f"🔄 Завантажую Embeddings: {MODEL_EMBEDDING_NAME}")
    return HuggingFaceEmbeddings(
        model_name=MODEL_EMBEDDING_NAME,
        model_kwargs={'device': 'cpu'}
    )

def get_llm_model():
    print(f"🔄 Підключаюсь до Ollama: {MODEL_LLM_NAME}")
    
    # Створюємо об'єкт (тут немає try-except, тому None не може повернутися)
    llm = ChatOllama(
        model=MODEL_LLM_NAME,
        temperature=0.3
    )
    
    # !!! ЦЕЙ РЯДОК НАЙВАЖЛИВІШИЙ !!!
    return llm