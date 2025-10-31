import pandas as pd
import ollama

# === Step 1: Load your CSV ===
df = pd.read_csv("anime.csv")

# === Step 2: Retrieval based on all columns ===
def get_relevant_anime(query, top_n=5):
    """Simple keyword-based search across all text columns."""
    query = query.lower()

    def row_match(row):
        text = " ".join([
            str(row.get('anime_id', '')),
            str(row.get('name', '')),
            str(row.get('genre', '')),
            str(row.get('type', '')),
            str(row.get('episodes', '')),
            str(row.get('rating', '')),
            str(row.get('members', ''))
        ]).lower()
        return any(word in text for word in query.split())

    matches = df[df.apply(row_match, axis=1)]
    return matches.head(top_n)

# === Step 3: Ask Ollama (Gemma 2B) ===
def ask_gemma(query):
    results = get_relevant_anime(query)
    if results.empty:
        context = "No matching anime found in the dataset."
    else:
        context = "\n".join([
            f"Name: {r['name']} | Genre: {r['genre']} | Type: {r['type']} | Episodes: {r['episodes']} | Rating: {r['rating']} | Members: {r['members']}"
            for _, r in results.iterrows()
        ])

    prompt = f"""
You are an anime expert assistant.
The user asked: "{query}"

Here are some relevant anime from the database:
{context}

Based only on this data, give a short helpful answer or recommendation.
But if the question is not regarding anime then answer naturally.
"""

    response = ollama.chat(
        model="gemma:2b",
        messages=[{"role": "user", "content": prompt}]
    )

    print("\n🤖:", response['message']['content'], "\n")

# === Step 4: Simple Chat Loop ===
if __name__ == "__main__":
    print("🎌 Anime Chatbot (Local Gemma 2B)\nType 'exit' to quit.\n")
    while True:
        query = input("You: ").strip()
        if not query:
            continue
        if query.lower() in ["exit", "quit"]:
            print("👋 Bye!")
            break
        ask_gemma(query)

