# AI Engineer Week 2 — Hybrid Document Search System

A Python-based document retrieval system that combines semantic search and keyword search to retrieve relevant information from PDF and TXT documents.

The project uses Google's Gemini embedding model, ChromaDB, BM25, and Reciprocal Rank Fusion (RRF) to improve document retrieval.

## Project Overview

This project demonstrates how to build a document search pipeline using modern AI and information retrieval techniques.

Users can place PDF and TXT documents inside the `documents/` directory and search their content using natural-language questions.

The system:
- Loads PDF and TXT documents.
- Extracts and splits document content into smaller chunks.
- Generates vector embeddings using Google's Gemini embedding model.
- Stores embeddings in ChromaDB.
- Performs semantic similarity search.
- Performs keyword-based search using BM25.
- Combines retrieval results using Reciprocal Rank Fusion.
- Maintains document synchronization to avoid unnecessary embedding generation.
- Handles document-loading and Gemini API errors.
- Includes automated regression tests.

**Important:** This project focuses on document retrieval. It retrieves relevant document chunks; it is not presented as a complete answer-generating conversational RAG application.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Gemini API | Text embedding generation |
| `gemini-embedding-2` | Embedding model |
| ChromaDB | Persistent vector storage |
| BM25 | Keyword-based retrieval |
| Reciprocal Rank Fusion | Combines semantic and keyword rankings |
| LlamaIndex | Document splitting |
| PyPDF | PDF text extraction |
| HTTPX | HTTP communication |
| python-dotenv | Environment variable management |
| unittest | Automated testing |

## System Architecture

```text
              DOCUMENT INDEXING
                     |
                     v
              PDF / TXT Files
                     |
                     v
              Document Loading
                     |
                     v
                  Chunking
                     |
                     v
          SHA256 Chunk Identification
                     |
                     v
        Document Synchronization
                     |
              +------+------+
              |             |
              v             v
       Gemini Embeddings   BM25 Index
              |             |
              v             |
           ChromaDB          |
              |             |
              +------+------+
                     |
                     v
                USER QUERY
                     |
              +------+------+
              |             |
              v             v
        Semantic Search  BM25 Search
              |             |
              +------+------+
                     |
                     v
          Reciprocal Rank Fusion
                     |
                     v
              Ranked Results
                     |
                     v
                User Output
```

## Project Structure

```text
AI_Engineer_Week2/
│
├── documents/
│   ├── ai_basics.txt
│   ├── api_basics.txt
│   ├── cloud_computing.txt
│   ├── cybersecurity.txt
│   ├── databases.txt
│   ├── data_analytics.txt
│   ├── machine_learning.txt
│   ├── pdf_test_document.pdf
│   ├── product_info.txt
│   ├── python_basics.txt
│   └── software_testing.txt
│
├── examples/
│   ├── main.py
│   ├── chromadb_demo.py
│   ├── chunking_demo.py
│   ├── distance_test.py
│   └── inspect_gemini_sdk.py
│
├── document_loader.py
├── gemini_embeddings.py
├── document_search.py
│
├── test_document_loader.py
├── test_gemini_errors.py
├── test_regression.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The `chroma_db/` directory is generated and maintained locally when the application runs. It is not required to be committed to GitHub.

## Key Features

### 1. Document Loading

- Supports PDF and TXT documents.
- Extracts text from supported files.
- Handles document-loading failures.
- Reports the number of successfully loaded and failed documents.

### 2. Document Chunking

Documents are divided into smaller chunks before embedding.

Current configuration:

| Parameter | Value |
|---|---:|
| Chunk size | 500 |
| Chunk overlap | 50 |

Chunking allows the retrieval system to find smaller, more relevant sections instead of searching entire documents as one large piece.

### 3. Gemini Embeddings

The project uses Google's `gemini-embedding-2` model to convert document chunks and user queries into numerical vector representations.

Embedding configuration:

| Parameter | Value |
|---|---:|
| Embedding dimensions | 768 |
| Maximum request attempts | 3 |

These embeddings help identify content based on semantic similarity.

### 4. Persistent Vector Storage

ChromaDB stores document embeddings and associated metadata.

The application checks existing document records and avoids generating embeddings unnecessarily when the stored content is already up to date.

### 5. Semantic Search

Semantic search retrieves document chunks based on the meaning of the user's query rather than requiring exact keyword matches.

### 6. BM25 Keyword Search

BM25 is used to retrieve document chunks based on keyword relevance.

The BM25 index is built from the current document chunks when the application starts.

It provides a complementary retrieval method to semantic search.

### 7. Hybrid Search Using RRF

The project combines semantic and BM25 rankings using Reciprocal Rank Fusion.

RRF helps combine the strengths of both retrieval approaches.

The current RRF constant is 60.

The semantic search relevance threshold is 0.40. Results with a ChromaDB cosine distance greater than this threshold are filtered out before hybrid ranking.

### 8. Document Synchronization

The application uses SHA256-based chunk identification to manage document changes.

It supports:
- Identifying existing chunks using stable content-based IDs.
- Avoiding duplicate chunk records.
- Detecting new content.
- Removing outdated records after synchronization verification.
- Keeping BM25 and ChromaDB records aligned.

### 9. Error Handling

The project includes handling for:
- Document-loading failures.
- Gemini API errors, including rate limits, timeouts, and server errors.
- Bounded retry handling with a maximum of three request attempts.
- Invalid, empty, or unsuccessful embedding responses.
- Embedding dimension and numerical-value validation.
- Empty retrieval results and other tested edge cases.

## Installation and Setup

### Prerequisites

Install the following:

- Python
- Visual Studio Code
- A Google Gemini API key

An internet connection is required for Gemini embedding requests.

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with the actual repository URL after publication.

Move into the project directory:

```bash
cd AI_Engineer_Week2
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Create a `.env` file in the project root.

Add:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
```

Replace the placeholder with your own Gemini API key.

**Security:** Never upload your actual `.env` file or API key to GitHub.

### 5. Add Documents

Place your PDF and TXT documents inside:

```text
documents/
```

The application reads supported documents from this directory.

### 6. Run the Application

```bash
python document_search.py
```

Enter a natural-language question when prompted.

Type `exit` to stop the application.

## Example Search

Example query:

```text
What is software testing?
```

The application performs:

1. Semantic search.
2. BM25 keyword search.
3. Hybrid ranking using RRF.
4. Retrieval of the highest-ranked document chunks.

Example relevant result:

```text
Source: software_testing.txt

Information:
Software Testing Fundamentals

Software testing is the process of checking an application
to find problems and to see whether it behaves as expected.
```

Actual search results depend on the documents available in the `documents/` directory.

## Running Automated Tests

The project uses Python's built-in `unittest` framework.

Run the complete test suite:

```bash
python -m unittest discover -v
```

The test suite covers document loading, Gemini error handling, and regression scenarios.

**Verified project result:** 34 tests passed successfully during the final verification.

## Verification Results

The final application verification was completed with the following results:

| Verification | Result |
|---|---|
| Supported documents found | 11 |
| Successfully loaded documents | 11 |
| Failed documents | 0 |
| Generated chunks | 12 |
| New embeddings required | 0 |
| ChromaDB records | 12 |
| BM25 and ChromaDB alignment | PASSED |
| Gemini embedding request | HTTP 200 OK |
| Query relevance check | PASSED |
| Hybrid search | Successfully returned results |
| Automated regression tests | 34/34 passed |

These results describe the verified project run. Results may differ when different documents are added or modified.

## Important Notes

- A valid Gemini API key is required for embedding requests.
- Do not commit `.env` or other secret files.
- The `chroma_db/` directory contains local persistent vector data and is excluded from version control.
- PDF text extraction depends on the PDF containing extractable text.
- The quality of retrieval depends on document content, chunking, embeddings, and query wording.
- The system retrieves relevant document chunks; it does not automatically generate a final natural-language answer using a separate LLM.

## Future Improvements

Possible future improvements include:

- Adding a web-based user interface.
- Supporting additional document formats.
- Adding more advanced retrieval evaluation.
- Improving retrieval quality with reranking.
- Adding answer generation using a language model.
- Adding deployment and monitoring.

## Author

AI Engineer Week 2 Final Project

Built as a practical project to explore document processing, embedding generation, vector databases, keyword retrieval, and hybrid search.

---

**Project Focus:** AI Engineering | Document Processing | Embeddings | Vector Databases | Semantic Search | BM25 | Hybrid Retrieval



# Week 3 – Complete RAG Architecture

## Project Overview

This project extends the Week 2 Hybrid Document Search System into a complete Retrieval-Augmented Generation (RAG) application.

Users can ask questions about their stored documents. The application retrieves relevant information using hybrid search and sends the selected context to a hosted LLM for answer generation.

## Architecture

1. Documents are loaded and split into chunks.
2. Gemini Embeddings converts document text into numerical vectors.
3. ChromaDB stores and retrieves document vectors.
4. BM25 performs keyword-based retrieval.
5. Reciprocal Rank Fusion combines semantic and keyword rankings.
6. The top relevant chunks are selected as context.
7. Groq API sends the context and user question to the Qwen model.
8. The model generates an answer using the supplied document context.

## Technologies Used

- Python
- LlamaIndex
- Gemini Embeddings
- ChromaDB
- BM25
- Reciprocal Rank Fusion (RRF)
- Groq API
- Qwen language model
- Pytest
- PyMuPDF
- Python dotenv

## Main Files

- `rag_pipeline.py` – Complete RAG question-answering pipeline.
- `gemini_embeddings.py` – Gemini embedding generation.
- `document_loader.py` – Document loading and processing.
- `document_search.py` – Hybrid document retrieval.
- `test_rag_pipeline.py` – RAG pipeline tests.
- `test_gemini_errors.py` – Embedding API error-handling tests.
- `test_document_loader.py` – Document loader tests.
- `test_regression.py` – Regression tests.
- `chroma_db/` – Persistent ChromaDB storage.
- `documents/` – Source documents.

## Run the Application

Activate the virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

Configure the following variables in `.env`:

```text
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=qwen/qwen3.8-27b
```

The Gemini API configuration required by the embedding module must also be present.

Run the application:

```bash
python rag_pipeline.py
```

## Run Automated Tests

Run the complete test suite:

```bash
python -m pytest -v
```

## Important RAG Behaviour

- Uses semantic and keyword retrieval.
- Combines rankings using RRF.
- Limits the LLM context to the selected document chunks.
- Instructs the LLM not to use outside knowledge.
- Returns an abstention message when no relevant chunks are retrieved.
- Handles empty model responses.
- Allows API errors to propagate instead of confusing them with missing document information.

## Security

API keys are stored in environment variables and must not be committed to GitHub.
