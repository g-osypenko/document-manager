import os
import arxiv  # Ця бібліотека вже є в тебе після pip install -r requirements.txt
import ssl  # <--- 1. Додаємо цю бібліотеку

# <--- 2. Додаємо цей магічний рядок. Він вимикає помилку SSL.
ssl._create_default_https_context = ssl._create_unverified_context
# Налаштування
DATA_FOLDER = "data"
SEARCH_QUERY = "Retrieval Augmented Generation"
MAX_PAPERS = 5

def download_arxiv_papers():
    # 1. Створюємо папку, якщо немає
    if not os.path.exists(DATA_FOLDER):
        os.makedirs(DATA_FOLDER)
        print(f"📂 Створено папку {DATA_FOLDER}")

    # 2. Пошук статей
    print(f"🔍 Шукаю статті по темі: '{SEARCH_QUERY}'...")
    client = arxiv.Client()
    search = arxiv.Search(
        query = SEARCH_QUERY,
        max_results = MAX_PAPERS,
        sort_by = arxiv.SortCriterion.Relevance
    )

    count = 0
    for result in client.results(search):
        # Очистка назви файлу від спецсимволів
        safe_title = "".join([c for c in result.title if c.isalnum() or c in (' ', '-', '_')]).strip()
        filename = f"{safe_title}.pdf"
        filepath = os.path.join(DATA_FOLDER, filename)
        
        if not os.path.exists(filepath):
            print(f"⬇️ Завантажую: {result.title}")
            result.download_pdf(filename=filepath)
            count += 1
        else:
            print(f"✅ Вже існує: {result.title}")

    print(f"\n🎉 Готово! Завантажено нових файлів: {count}. Перевіряй папку '{DATA_FOLDER}/'")

if __name__ == "__main__":
    download_arxiv_papers()