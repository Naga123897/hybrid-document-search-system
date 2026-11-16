import contextlib
import io
import runpy
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

import chromadb
from llama_index.core.schema import Document
from llama_index.core.node_parser import SentenceSplitter


APP_PATH = Path(__file__).with_name("document_search.py")


class FullRegressionTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.temp_dir.name) / "test_chroma_db")

    def tearDown(self):
        # Release cached ChromaDB clients before deleting temporary files.
        from chromadb.api.client import SharedSystemClient
        import gc

        SharedSystemClient.clear_system_cache()
        gc.collect()
        self.temp_dir.cleanup()

    def make_embedding(self, text):
        # Return a valid 768-dimensional test embedding.
        if text.startswith("task: search result"):
            return [-1.0] + [0.0] * 767

        return [1.0] + [0.0] * 767

    def run_application(self, documents, query, irrelevant=False):

        real_client = chromadb.PersistentClient

        embedding_function = Mock(
            side_effect=(
                lambda text: (
                    [-1.0] + [0.0] * 767
                    if irrelevant and text.startswith("task: search result")
                    else [1.0] + [0.0] * 767
                )
            )
        )

        def temporary_client_factory(path):
            return real_client(path=self.db_path)

        output = io.StringIO()

        with (
            patch(
                "document_loader.load_documents",
                return_value=documents
            ),
            patch(
                "gemini_embeddings.generate_embedding",
                embedding_function
            ),
            patch(
                "chromadb.PersistentClient",
                side_effect=temporary_client_factory
            ),
            patch(
                "builtins.input",
                side_effect=[query, "exit"]
            ),
            contextlib.redirect_stdout(output)
        ):
            runpy.run_path(
                str(APP_PATH),
                run_name="__main__"
            )

        return output.getvalue(), embedding_function

    def get_collection(self):
        client = chromadb.PersistentClient(path=self.db_path)
        return client.get_collection("document_chunks")

    # TEST 1: Full application integration and initial synchronization

    def test_full_application_initial_sync(self):

        documents = [
            Document(
                text="Software testing verifies that an application works correctly.",
                metadata={"file_name": "software_testing.txt"}
            )
        ]

        output, _ = self.run_application(
            documents,
            "software testing"
        )

        self.assertIn(
            "Current document records verified successfully!",
            output
        )

        self.assertIn(
            "BM25 and ChromaDB alignment: PASSED",
            output
        )

        self.assertIn(
            "KEYWORD SEARCH (BM25)",
            output
        )

        self.assertIn(
            "FINAL HYBRID SEARCH",
            output
        )

        self.assertEqual(self.get_collection().count(), 1)

    # TEST 2: Duplicate prevention after application restart

    def test_duplicate_prevention(self):

        documents = [
            Document(
                text="Python is a programming language.",
                metadata={"file_name": "python.txt"}
            )
        ]

        self.run_application(documents, "Python programming")

        self.assertEqual(self.get_collection().count(), 1)

        output, embedding_function = self.run_application(
            documents,
            "Python programming"
        )

        self.assertIn(
            "No new embeddings required.",
            output
        )

        # Only the search query needs an embedding on the second run.
        self.assertEqual(embedding_function.call_count, 1)

        self.assertEqual(self.get_collection().count(), 1)

    # TEST 3: Outdated chunk removal

    def test_outdated_chunk_removal(self):

        old_documents = [
            Document(
                text="Software testing checks application quality.",
                metadata={"file_name": "topic.txt"}
            )
        ]

        new_documents = [
            Document(
                text="Database systems store structured information.",
                metadata={"file_name": "topic.txt"}
            )
        ]

        self.run_application(old_documents, "software testing")

        self.assertEqual(self.get_collection().count(), 1)

        output, _ = self.run_application(
            new_documents,
            "database systems"
        )

        self.assertIn("Removed outdated chunks: 1", output)

        collection = self.get_collection()

        self.assertEqual(collection.count(), 1)

        records = collection.get(include=["documents"])

        self.assertEqual(
            records["documents"][0],
            new_documents[0].text
        )

    # TEST 4: Semantic search rejects irrelevant results

    def test_semantic_irrelevant_query_rejection(self):

        documents = [
            Document(
                text="Software testing verifies application quality.",
                metadata={"file_name": "testing.txt"}
            )
        ]

        output, _ = self.run_application(
            documents,
            "Who is the president of Atlantis?",
            irrelevant=True
        )

        self.assertIn(
            "No relevant results found for your question.",
            output
        )

    # TEST 5: BM25 handles queries with no keyword matches

    def test_bm25_empty_keyword_results(self):

        documents = [
            Document(
                text="Software testing verifies application quality.",
                metadata={"file_name": "testing.txt"}
            )
        ]

        output, _ = self.run_application(
            documents,
            "unmatchedtoken"
        )

        self.assertIn(
            "No keyword matches found by BM25.",
            output
        )

        # Semantic results should still be available.
        self.assertIn(
            "FINAL HYBRID SEARCH",
            output
        )

        self.assertIn("Result: 1", output)

    # TEST 6: Empty user query

    def test_empty_user_query(self):

        documents = [
            Document(
                text="Python is a programming language.",
                metadata={"file_name": "python.txt"}
            )
        ]

        output, embedding_function = self.run_application(
            documents,
            ""
        )

        self.assertIn(
            "Please enter a question.",
            output
        )

        # No query embedding should be generated.
        self.assertEqual(embedding_function.call_count, 1)

    # TEST 7: Chunking creates multiple chunks

    def test_document_chunking(self):

        document = Document(
            text=("Sentence one explains testing. Sentence two explains quality. ") * 100,
            metadata={"file_name": "chunk_test.txt"}
        )

        splitter = SentenceSplitter(
            chunk_size=100,
            chunk_overlap=20
        )

        nodes = splitter.get_nodes_from_documents([document])

        self.assertGreater(len(nodes), 1)

        for node in nodes:
            self.assertTrue(node.text.strip())

    # TEST 8: ChromaDB data persists after reconnecting


    # TEST 8: ChromaDB data persists after reconnecting

    def test_chromadb_persistence(self):

        client = chromadb.PersistentClient(path=self.db_path)

        collection = client.get_or_create_collection(
            name="persistence_test",
            metadata={"hnsw:space": "cosine"}
        )

        collection.upsert(
            ids=["test-id-1"],
            documents=["Persistent test document"],
            embeddings=[[1.0, 0.0, 0.0]]
        )

        # Release the first client before reconnecting.
        del collection
        del client

        import gc
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()
        gc.collect()

        # Reconnect to the same persistent storage.
        new_client = chromadb.PersistentClient(path=self.db_path)

        new_collection = new_client.get_collection(
            "persistence_test"
        )

        self.assertEqual(new_collection.count(), 1)

        records = new_collection.get(
            ids=["test-id-1"],
            include=["documents"]
        )

        self.assertEqual(
            records["documents"][0],
            "Persistent test document"
        )
