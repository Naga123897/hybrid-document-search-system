import os
import re
import hashlib

import chromadb

from document_loader import load_documents
from llama_index.core.node_parser import SentenceSplitter
from rank_bm25 import BM25Okapi


# ==========================================
# STEP 1: LOAD GEMINI EMBEDDING SERVICE
# ==========================================

from gemini_embeddings import generate_embedding


# ==========================================
# STEP 2: CONNECT TO CHROMADB
# ==========================================

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="document_chunks",
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# STEP 3: LOAD DOCUMENTS SAFELY
# ==========================================

print("\nLoading documents...")

documents = load_documents("documents")

print("Total loaded documents:", len(documents))

# ==========================================
# STEP 4: SPLIT DOCUMENTS INTO CHUNKS
# ==========================================

splitter = SentenceSplitter(
    chunk_size=500,
    chunk_overlap=50
)

nodes = splitter.get_nodes_from_documents(documents)

print("Total chunks generated:", len(nodes))


# ==========================================
# STEP 5: PREPARE CHUNKS AND UNIQUE IDS
# ==========================================

all_chunks = []

for index, node in enumerate(nodes):

    source_file = (
        node.metadata.get("file_name")
        or os.path.basename(
            node.metadata.get("file_path", "unknown")
        )
    )

    chunk_text = node.text.strip()

    if not chunk_text:
        continue

    unique_text = f"{source_file}:{index}:{chunk_text}"

    chunk_id = hashlib.sha256(
        unique_text.encode("utf-8")
    ).hexdigest()

    all_chunks.append({
        "id": chunk_id,
        "text": chunk_text,
        "source": source_file,
        "chunk_index": index,
        "page_label": node.metadata.get("page_label")
    })


# ==========================================
# STEP 6: CHECK EXISTING CHROMADB RECORDS
# ==========================================

existing_records = collection.get()

existing_ids = set(existing_records["ids"])

required_ids = {
    chunk["id"] for chunk in all_chunks
}

# Identify outdated records, but do not delete them yet
stale_ids = existing_ids - required_ids

# Find chunks that are not yet stored
new_chunks = [
    chunk for chunk in all_chunks
    if chunk["id"] not in existing_ids
]

print("New chunks to embed:", len(new_chunks))
print("Outdated chunks to remove:", len(stale_ids))

# ==========================================
# STEP 7: GENERATE GEMINI EMBEDDINGS
# ==========================================

new_ids = []
new_documents = []
new_embeddings = []
new_metadatas = []

for chunk in new_chunks:

    formatted_text = (
        f"title: {chunk['source']} | "
        f"text: {chunk['text']}"
    )

    # Generate and validate embedding
    embedding = generate_embedding(formatted_text)

    new_ids.append(chunk["id"])
    new_documents.append(chunk["text"])
    new_embeddings.append(embedding)

    chunk_metadata = {
        "source": chunk["source"],
        "chunk_index": chunk["chunk_index"]
    }

    if chunk["page_label"] is not None:
        chunk_metadata["page_label"] = chunk["page_label"]

    new_metadatas.append(chunk_metadata)


# Store all new embeddings together
if new_chunks:

    collection.upsert(
        ids=new_ids,
        documents=new_documents,
        embeddings=new_embeddings,
        metadatas=new_metadatas
    )

    print("New document embeddings stored successfully!")

else:

    print("No new embeddings required.")

# Update metadata for chunks that are already stored
existing_chunks_to_update = [
    chunk for chunk in all_chunks
    if chunk["id"] in existing_ids
]

if existing_chunks_to_update:
    updated_metadatas = []

    for chunk in existing_chunks_to_update:
        chunk_metadata = {
            "source": chunk["source"],
            "chunk_index": chunk["chunk_index"]
        }

        if chunk["page_label"] is not None:
            chunk_metadata["page_label"] = chunk["page_label"]

        updated_metadatas.append(chunk_metadata)

    collection.update(
        ids=[chunk["id"] for chunk in existing_chunks_to_update],
        metadatas=updated_metadatas
    )

    print("Existing chunk metadata updated successfully!")


# ==========================================
# VERIFY CURRENT RECORDS BEFORE CLEANUP
# ==========================================

verification_records = collection.get(
    include=["documents"]
)

verification_ids = set(verification_records["ids"])

missing_ids = required_ids - verification_ids

verification_text_lookup = dict(
    zip(
        verification_records["ids"],
        verification_records["documents"]
    )
)

mismatched_chunks = [
    chunk["id"]
    for chunk in all_chunks
    if verification_text_lookup.get(chunk["id"]) != chunk["text"]
]

if missing_ids or mismatched_chunks:

    raise RuntimeError(
        "Document synchronization verification failed. "
        f"Missing records: {len(missing_ids)}, "
        f"Mismatched records: {len(mismatched_chunks)}. "
        "Outdated records were not deleted."
    )

print("Current document records verified successfully!")


# ==========================================
# REMOVE OUTDATED RECORDS AFTER VERIFICATION
# ==========================================

if stale_ids:

    collection.delete(ids=list(stale_ids))

    print("Removed outdated chunks:", len(stale_ids))


print("Total records in ChromaDB:", collection.count())

# ==========================================
# VALIDATE BM25 AND CHROMADB ALIGNMENT
# ==========================================

stored_records = collection.get(
    include=["documents", "metadatas"]
)

stored_ids = set(stored_records["ids"])

current_ids = {
    chunk["id"] for chunk in all_chunks
}

if stored_ids != current_ids:
    raise RuntimeError(
        "BM25 and ChromaDB chunk IDs are not aligned."
    )

stored_text_lookup = dict(
    zip(
        stored_records["ids"],
        stored_records["documents"]
    )
)

for chunk in all_chunks:

    stored_text = stored_text_lookup.get(chunk["id"])

    if stored_text != chunk["text"]:
        raise RuntimeError(
            f"Document mismatch detected: {chunk['source']}"
        )

print("BM25 and ChromaDB alignment: PASSED")


# ==========================================
# STEP 8: PREPARE BM25 KEYWORD SEARCH
# ==========================================

def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


tokenized_documents = [
    tokenize(chunk["text"])
    for chunk in all_chunks
]

bm25 = BM25Okapi(tokenized_documents)

chunk_lookup = {
    chunk["id"]: chunk
    for chunk in all_chunks
}


# ==========================================
# STEP 9: ACCEPT USER QUESTIONS
# ==========================================
RELEVANCE_THRESHOLD = 0.40

while True:

    user_query = input(
        "\nEnter your question (or type 'exit' to stop): "
    )

    if user_query.strip().lower() == "exit":

        print("Document search completed. Goodbye!")
        break

    if not user_query.strip():

        print("Please enter a question.")
        continue

    if collection.count() == 0:

        print("No documents are available for searching.")
        continue


    # ======================================
    # A. SEMANTIC SEARCH USING CHROMADB
    # ======================================

    formatted_query = (
        f"task: search result | query: {user_query}"
    )

    query_embedding = generate_embedding(formatted_query)

    semantic_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    semantic_ids = semantic_results["ids"][0]

    semantic_distances = semantic_results["distances"][0]

    # Filter semantic results using the relevance threshold
    filtered_semantic_results = [
        (chunk_id, distance)
        for chunk_id, distance in zip(
            semantic_ids,
            semantic_distances
        )
        if distance <= RELEVANCE_THRESHOLD
    ]

    # Reject query if no semantic results pass
    if not filtered_semantic_results:

        print("\nNo relevant results found for your question.")
        print("Please try asking a question related to the available documents.")

        continue

    # Keep only relevant semantic IDs
    semantic_ids = [
        chunk_id
        for chunk_id, distance in filtered_semantic_results
    ]

    best_distance = min(
        distance
        for chunk_id, distance in filtered_semantic_results
    )

    print("\nBest Semantic Distance:", round(best_distance, 4))
    print("\nQuery relevance check: PASSED")


    # ======================================
    # B. KEYWORD SEARCH USING BM25
    # ======================================

    tokenized_query = tokenize(user_query)

    bm25_scores = bm25.get_scores(tokenized_query)

    keyword_indices = sorted(
        [
            i for i in range(len(bm25_scores))
            if bm25_scores[i] > 0
        ],
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:5]

    keyword_ids = [
        all_chunks[i]["id"]
        for i in keyword_indices
    ]


    # ======================================
    # C. COMBINE RESULTS USING RRF
    # ======================================

    rrf_scores = {}

    rrf_constant = 60

    # Add semantic search rankings
    for rank, chunk_id in enumerate(
        semantic_ids, start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

    # Add keyword search rankings
    for rank, chunk_id in enumerate(
        keyword_ids, start=1
    ):

        rrf_scores[chunk_id] = (
            rrf_scores.get(chunk_id, 0)
            + 1 / (rrf_constant + rank)
        )

    final_results = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


    # ======================================
    # D. DISPLAY SEARCH RESULTS
    # ======================================

    print("\n========== SEMANTIC SEARCH ==========")

    for rank, chunk_id in enumerate(
        semantic_ids, start=1
    ):

        chunk = chunk_lookup[chunk_id]

        print(
            f"{rank}. {chunk['source']} "
            f"(Chunk {chunk['chunk_index']})"
        )



    print("\n========== KEYWORD SEARCH (BM25) ==========")

    if not keyword_ids:
        print("No keyword matches found by BM25.")

    else:
        for rank, chunk_id in enumerate(
            keyword_ids, start=1
        ):

            chunk = chunk_lookup[chunk_id]

            print(
                f"{rank}. {chunk['source']} "
                f"(Chunk {chunk['chunk_index']})"
            )


    print("\n========== FINAL HYBRID SEARCH ==========")

    if not final_results:

        print("No matching results found.")

    for rank, (chunk_id, score) in enumerate(
        final_results[:5], start=1
    ):

        chunk = chunk_lookup[chunk_id]

        print("\nResult:", rank)
        print("Source:", chunk["source"])
        print("Chunk number:", chunk["chunk_index"])
        print("Information:", chunk["text"])
        print("Combined RRF score:", round(score, 5))
