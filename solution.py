import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
from dotenv import load_dotenv
import os
import json
import re

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

df = pd.read_csv("data.csv")

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\u0590-\u05ff\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

df['clean_name'] = df['product_name'].apply(preprocess)


def deduplicate_embeddings(df, threshold=0.85):
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    embeddings = model.encode(df['clean_name'].tolist())
    sim_matrix = cosine_similarity(embeddings)

    n = len(df)
    visited = [False] * n
    groups = []

    for i in range(n):
        if not visited[i]:
            group = [i]
            visited[i] = True
            for j in range(i + 1, n):
                if not visited[j] and sim_matrix[i][j] >= threshold:
                    group.append(j)
                    visited[j] = True
            groups.append(group)

    results = []
    for group in groups:
        group_df = df.iloc[group]
        best_name = group_df.loc[group_df['product_name'].str.len().idxmax(), 'product_name']
        results.append({'product_name': best_name, 'price': group_df['price'].min()})

    return pd.DataFrame(results)


def deduplicate_llm(df):
    prompt = f"""You are a product deduplication engine.
Given the following product list:
{df[['product_name', 'price']].to_string(index=False)}

Task:
1. Identify duplicate products (ignore language/spelling differences)
2. For each group of duplicates, keep one representative name and the lowest price
3. Return ONLY a JSON array: [{{"product_name": "...", "price": 0}}]"""

    print("\n--- Prompt sent to LLM ---")
    print(prompt)
    print("\n[NOTE] LLM mode requires a valid Gemini API key with available quota.")
    print("To enable: set GEMINI_API_KEY in your .env file.")

    try:
        response = client.models.generate_content(
            model='gemini-2.0-flash-lite',
            contents=prompt
        )
        text = re.sub(r'```json|```', '', response.text.strip()).strip()
        return pd.DataFrame(json.loads(text))
    except Exception as e:
        print(f"\n[ERROR] LLM call failed: {e}")
        exit()


if __name__ == "__main__":
    print("Select mode:")
    print("1 — Embeddings (fast, free)")
    print("2 — LLM Gemini (accurate)")

    choice = input("\nChoice (1/2): ").strip()

    print("\n--- Products before deduplication ---")
    print(df[['product_name', 'price']].to_string(index=False))

    if choice == '1':
        print("\nRunning Embeddings...")
        result = deduplicate_embeddings(df)
    elif choice == '2':
        print("\nRunning LLM...")
        result = deduplicate_llm(df)
    else:
        print("Invalid choice")
        exit()

    print("\n--- Products after deduplication ---")
    print(result.to_string(index=False))
    print(f"\nBefore: {len(df)} | After: {len(result)} | Removed: {len(df) - len(result)}")