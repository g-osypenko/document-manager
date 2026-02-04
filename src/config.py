import os

# Шляхи
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data")
CHROMA_PATH = os.path.join(PROJECT_ROOT, "chroma_db_new")

# Налаштування моделей
MODEL_LLM_NAME = "qwen3:8b" 
MODEL_EMBEDDING_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Параметри нарізки тексту
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100