# src/history.py
import json
import os

HISTORY_FILE = "chat_history.json"

def load_chat_history():
    """Завантажує історію при старті. Якщо файлу немає - повертає пустий список."""
    if not os.path.exists(HISTORY_FILE):
        return []
    
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

def save_chat_history(messages):
    """Зберігає весь список повідомлень у файл."""
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(messages, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Помилка збереження: {e}")