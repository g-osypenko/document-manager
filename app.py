# app.py
import streamlit as st
import os
from src.vector_store import get_vectorstore, create_vectorstore_from_docs
from src.config import MODEL_LLM_NAME, DATA_PATH
from src.rag_engine import RagEngine
from src.history import load_chat_history, save_chat_history # <--- Імпортуємо пам'ять

# Допоміжна функція: перетворює список повідомлень у текст для AI
# AI не розуміє JSON, йому треба текст типу "User: привіт... AI: здоров"
def format_history_for_ai(messages):
    history_str = ""
    # Беремо останні 6 повідомлень, щоб не перевантажувати пам'ять
    for msg in messages[-6:]: 
        role = "Користувач" if msg["role"] == "user" else "Асистент"
        history_str += f"{role}: {msg['content']}\n"
    return history_str

def save_uploaded_file(uploaded_file):
    if not os.path.exists(DATA_PATH):
        os.makedirs(DATA_PATH)
    file_path = os.path.join(DATA_PATH, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

def main():
    st.set_page_config(page_title="RAG Assistant", page_icon="🤖", layout="wide")
    
    # --- БОКОВА ПАНЕЛЬ ---
    with st.sidebar:
        st.header("🗂️ Документи")
        uploaded_files = st.file_uploader("Завантажити PDF", type=["pdf"], accept_multiple_files=True)
        
        if uploaded_files:
            for file in uploaded_files:
                save_uploaded_file(file)
            st.success(f"Завантажено: {len(uploaded_files)}")
            
        if st.button("🔄 Оновити Базу Знань"):
            with st.spinner("Читаю документи..."):
                _, msg = create_vectorstore_from_docs()
                st.info(msg)
        
        st.divider()
        # Кнопка для очищення історії (корисно для тестів)
        if st.button("🗑️ Очистити історію чату"):
            st.session_state.messages = []
            save_chat_history([])
            st.rerun()

    st.title("🤖 Мій AI Асистент (з пам'яттю)")

    # --- ЗАВАНТАЖЕННЯ ІСТОРІЇ ---
    if "messages" not in st.session_state:
        # Завантажуємо з файлу при старті!
        st.session_state.messages = load_chat_history()

    # Відображення чату
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("Джерела"):
                    for src in message["sources"]:
                        st.caption(src)

    # --- ОБРОБКА ПИТАННЯ ---
    if prompt := st.chat_input("Задай питання..."):
        # 1. Показуємо питання юзера
        st.session_state.messages.append({"role": "user", "content": prompt})
        save_chat_history(st.session_state.messages) # Зберігаємо
        with st.chat_message("user"):
            st.markdown(prompt)

        vectorstore = get_vectorstore()
        if not vectorstore:
            st.error("Спочатку завантаж документи і натисни 'Оновити Базу'.")
            return

        with st.chat_message("assistant"):
            with st.spinner("Думаю..."):
                # 2. Готуємо контекст
                engine = RagEngine(vectorstore)
                chain = engine.get_chain()
                
                # Формуємо історію текстом для моделі
                history_text = format_history_for_ai(st.session_state.messages[:-1])
                
                # 3. Запускаємо AI
                # Передаємо словник з двома ключами: питання та історія
                result = chain.invoke({
                    "question": prompt, 
                    "chat_history": history_text
                })
                
                answer = result["answer"]
                sources = list(set([os.path.basename(doc.metadata.get("source", "")) for doc in result["context"]]))

                st.markdown(answer)
                if sources:
                    with st.expander("Джерела"):
                        for s in sources:
                            st.caption(s)

                # 4. Зберігаємо відповідь AI
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": answer,
                    "sources": sources
                })
                save_chat_history(st.session_state.messages) # Зберігаємо

if __name__ == "__main__":
    main()