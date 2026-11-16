
import os
import chromadb

from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi


# STEP 1: Load API key
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY not found in .env file")


# STEP 2: Connect to Gemini
gemini_client = genai.Client(api_key=api_key)


# STEP 3: Connect to ChromaDB
chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)


# STEP 4: Create or access collection
collection = chroma_client.get_or_create_collection(
    name="smartphone_vectors",
    metadata={"hnsw:space": "cosine"}
)


# STEP 5: Prepare smartphone information
smartphones = [
    {
        "id": "phone_1",
        "text": "Samsung Galaxy smartphone has a powerful processor, high-quality camera and long battery life.",
        "brand": "Samsung"
    },
    {
        "id": "phone_2",
        "text": "Apple iPhone offers an excellent camera, premium design and smooth performance.",
        "brand": "Apple"
    },
    {
        "id": "phone_3",
        "text": "OnePlus smartphone supports fast charging, powerful performance and a large display.",
        "brand": "OnePlus"
    },
    {
        "id": "phone_4",
        "text": "Xiaomi smartphone offers affordable pricing, good battery backup and useful features.",
        "brand": "Xiaomi"
    }
]


# STEP 6: Generate and store embeddings
ids = []
documents = []
embeddings = []
metadatas = []

for phone in smartphones:

    formatted_text = (
        f"title: {phone['brand']} Smartphone | "
        f"text: {phone['text']}"
    )

    response = gemini_client.models.embed_content(
        model="gemini-embedding-2",
        contents=formatted_text,
        config=types.EmbedContentConfig(
            output_dimensionality=768
        )
    )

    embedding = response.embeddings[0].values

    ids.append(phone["id"])
    documents.append(phone["text"])
    embeddings.append(embedding)

    metadatas.append({
        "brand": phone["brand"],
        "category": "Smartphone"
    })


collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print("Smartphone information stored successfully!")
print("Total records:", collection.count())


# STEP 7: Prepare BM25 keyword search
tokenized_documents = [
    phone["text"].lower().split()
    for phone in smartphones
]

bm25 = BM25Okapi(tokenized_documents)

# Connect each document ID with its information
phone_lookup = {
    phone["id"]: phone
    for phone in smartphones
}


# STEP 8: Accept multiple questions
while True:

    user_query = input(
        "\nEnter your question (or type 'exit' to stop): "
    )

    if user_query.lower() == "exit":
        print("Hybrid search completed. Goodbye!")
        break

    if not user_query.strip():
        print("Please enter a question.")
        continue

    # --------------------------------
    # A. SEMANTIC SEARCH
    # --------------------------------

    formatted_query = (
        f"task: search result | query: {user_query}"
    )

    query_response = gemini_client.models.embed_content(
        model="gemini-embedding-2",
        contents=formatted_query,
        config=types.EmbedContentConfig(
            output_dimensionality=768
        )
    )

    query_embedding = query_response.embeddings[0].values

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5
    )

    semantic_ids = semantic_results["ids"][0]

    # --------------------------------
    # B. KEYWORD SEARCH USING BM25
    # --------------------------------

    tokenized_query = user_query.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    keyword_indices = sorted(
        [
            i for i in range(len(bm25_scores))
            if bm25_scores[i] > 0
        ],
        key=lambda i: bm25_scores[i],
        reverse=True
    )

    keyword_ids = [
        smartphones[i]["id"]
        for i in keyword_indices
    ]

    # --------------------------------
    # C. COMBINE BOTH RANKINGS USING RRF
    # --------------------------------

    rrf_scores = {}

    rrf_constant = 60

    # Add semantic search rankings
    for rank, phone_id in enumerate(semantic_ids, start=1):

        rrf_scores[phone_id] = (
            rrf_scores.get(phone_id, 0)
            + 1 / (rrf_constant + rank)
        )

    # Add keyword search rankings
    for rank, phone_id in enumerate(keyword_ids, start=1):

        rrf_scores[phone_id] = (
            rrf_scores.get(phone_id, 0)
            + 1 / (rrf_constant + rank)
        )

    # Sort documents using combined scores
    final_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # --------------------------------
    # D. DISPLAY FINAL RESULTS
    # --------------------------------

    print("\n========== SEMANTIC SEARCH ==========")

    for rank, phone_id in enumerate(semantic_ids, start=1):
        print(rank, "-", phone_lookup[phone_id]["brand"])

    print("\n========== KEYWORD SEARCH (BM25) ==========")

    for rank, phone_id in enumerate(keyword_ids, start=1):
        print(rank, "-", phone_lookup[phone_id]["brand"])

    print("\n========== FINAL HYBRID SEARCH ==========")

    for rank, (phone_id, score) in enumerate(final_results[:5], start=1):

        phone = phone_lookup[phone_id]

        print("\nResult:", rank)
        print("Brand:", phone["brand"])
        print("Information:", phone["text"])
        print("Combined RRF score:", round(score, 5))
