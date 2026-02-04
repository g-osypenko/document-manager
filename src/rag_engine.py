# src/rag_engine.py
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from src.config import MODEL_LLM_NAME
from typing import List, Dict

def format_docs(docs: List) -> str:
    return "\n\n".join(doc.page_content for doc in docs)

class RagEngine:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.llm = ChatOllama(model=MODEL_LLM_NAME, temperature=0.3)
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

    def get_chain(self):
        template = """
        Ти — розумний асистент. Твоя задача — відповідати на питання, використовуючи контекст з документів.
        
        Важливі правила:
        1. Відповідай, спираючись ТІЛЬКИ на наданий нижче Контекст.
        2. Враховуй Історію діалогу, щоб розуміти уточнюючі питання.
        3. Якщо інформації немає в документах, скажи "Інформації немає в документах".
        
        Історія діалогу:
        {chat_history}
        
        Контекст з документів:
        {context}

        Поточне питання: {question}
        """
        prompt = ChatPromptTemplate.from_template(template)

        # ВИПРАВЛЕННЯ ТУТ:
        # Використовуємо лямбда-функцію або itemgetter, щоб дістати 'question' для ретривера
        chain = (
            RunnableParallel({
                "context": (lambda x: x["question"]) | self.retriever, 
                "question": lambda x: x["question"],
                "chat_history": lambda x: x["chat_history"]
            })
            .assign(answer=(
                RunnablePassthrough.assign(
                    context=lambda x: format_docs(x["context"])
                )
                | prompt
                | self.llm
                | StrOutputParser()
            ))
        )
        
        return chain