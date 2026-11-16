
import os
import chromadb

from dotenv import load_dotenv
from google import genai
from google.genai import types


# Load API key from .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("GOOGLE_API_KEY is missing from .env")


# Initialize Gemini
client = genai.Client(api_key=api_key)

# Connect to existing ChromaDB
chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_collection(
    name="document_chunks"
)

# Test queries
queries = [
    "What is software testing?",
    "What is Python used for?",
    "How does SQL work with databases?",
    "Who is the president of Atlantis?"
]

print("\nTotal records:", collection.count())

# Test each query
for query in queries:

    print("\n" + "=" * 65)
    print("QUERY:", query)
    print("=" * 65)

    # Generate query embedding
    response = client.models.embed_content(
        model="gemini-embedding-2",
        contents=query,
        config=types.EmbedContentConfig(
            output_dimensionality=768
        )
    )

    embedding = response.embeddings[0].values

    # Retrieve top 3 matching chunks
    results = collection.query(
        query_embeddings=[embedding],
        n_results=min(3, collection.count()),
        include=["distances", "metadatas"]
    )

    distances = results["distances"][0]
    metadatas = results["metadatas"][0]

    for i, (distance, metadata) in enumerate(
        zip(distances, metadatas), start=1
    ):
        print(f"\nResult {i}")
        print("Source:", metadata)
        print("Cosine Distance:", round(distance, 4))
