
import rag_pipeline as rag


def test_build_context_includes_document_information():

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "text": "A primary key uniquely identifies each row."
        }
    ]

    context = rag.build_context(chunks)

    assert "databases.txt" in context
    assert "A primary key uniquely identifies each row." in context


def test_generate_answer_without_chunks():

    answer = rag.generate_answer(
        "What is a primary key?",
        []
    )

    assert answer == (
        "I don't know based on the provided documents."
    )


def test_retrieve_chunks_returns_maximum_three(monkeypatch):

    # Use existing chunk IDs for this test.
    chunk_ids = [
        chunk["id"] for chunk in rag.all_chunks[:5]
    ]

    # Mock the embedding function.
    monkeypatch.setattr(
        rag,
        "generate_embedding",
        lambda text: [0.1] * 768
    )

    # Mock ChromaDB results.
    monkeypatch.setattr(
        rag.collection,
        "query",
        lambda **kwargs: {
            "ids": [chunk_ids],
            "distances": [[0.10, 0.20, 0.30, 0.50, 0.60]]
        }
    )

    # Give BM25 positive scores for this controlled test.
    scores = [
        float(len(rag.all_chunks) - i)
        for i in range(len(rag.all_chunks))
    ]

    monkeypatch.setattr(
        rag.bm25,
        "get_scores",
        lambda tokens: scores
    )

    results = rag.retrieve_chunks(
        "What is a primary key?"
    )

    assert len(results) <= 3
    assert len(results) > 0



def test_retrieve_chunks_rejects_irrelevant_results(monkeypatch):

    chunk_ids = [
        chunk["id"] for chunk in rag.all_chunks[:5]
    ]

    monkeypatch.setattr(
        rag,
        "generate_embedding",
        lambda text: [0.1] * 768
    )

    # Simulate irrelevant semantic search results.
    monkeypatch.setattr(
        rag.collection,
        "query",
        lambda **kwargs: {
            "ids": [chunk_ids],
            "distances": [[0.70, 0.75, 0.80, 0.85, 0.90]]
        }
    )

    # Simulate BM25 finding no keyword matches.
    monkeypatch.setattr(
        rag.bm25,
        "get_scores",
        lambda tokens: [0.0] * len(rag.all_chunks)
    )

    results = rag.retrieve_chunks(
        "What are the reasons for delivery delays?"
    )

    assert results == []


def test_answer_question_stops_when_no_chunks(monkeypatch):

    monkeypatch.setattr(
        rag,
        "retrieve_chunks",
        lambda query: []
    )

    # If Groq generation is called, this test should fail.
    monkeypatch.setattr(
        rag,
        "generate_answer",
        lambda query, chunks: (_ for _ in ()).throw(
            AssertionError("Groq should not be called.")
        )
    )

    # The function should safely stop without generating an answer.
    rag.answer_question(
        "What are the reasons for delivery delays?"
    )



def test_retrieve_chunks_uses_bm25_when_semantic_has_no_hits(
    monkeypatch
):

    chunk_ids = [
        chunk["id"] for chunk in rag.all_chunks[:5]
    ]

    monkeypatch.setattr(
        rag,
        "generate_embedding",
        lambda text: [0.1] * 768
    )

    monkeypatch.setattr(
        rag.collection,
        "query",
        lambda **kwargs: {
            "ids": [chunk_ids],
            "distances": [[0.70, 0.75, 0.80, 0.85, 0.90]]
        }
    )

    scores = [0.0] * len(rag.all_chunks)
    scores[0] = 2.0

    monkeypatch.setattr(
        rag.bm25,
        "get_scores",
        lambda tokens: scores
    )

    results = rag.retrieve_chunks(
        "What is a primary key?"
    )

    assert len(results) > 0
    assert results[0]["id"] == chunk_ids[0]


def test_generate_answer_uses_retrieved_context(monkeypatch):

    from types import SimpleNamespace

    captured = {}

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="A primary key uniquely identifies a row."
                )
            )
        ]
    )

    def fake_create(**kwargs):

        captured.update(kwargs)

        return fake_response

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=fake_create
            )
        )
    )

    monkeypatch.setattr(
        rag,
        "groq_client",
        fake_client
    )

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer(
        "What is a primary key?",
        chunks
    )

    assert answer == (
        "A primary key uniquely identifies a row."
    )

    user_message = captured["messages"][1]["content"]

    assert "What is a primary key?" in user_message
    assert "A primary key uniquely identifies each row." in user_message
    assert "databases.txt" in user_message



def test_generate_answer_handles_empty_choices(monkeypatch):

    from types import SimpleNamespace

    fake_response = SimpleNamespace(
        choices=[]
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: fake_response
            )
        )
    )

    monkeypatch.setattr(
        rag,
        "groq_client",
        fake_client
    )

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer(
        "What is a primary key?",
        chunks
    )

    assert answer == "The model returned an empty answer."


def test_generate_answer_handles_missing_message(monkeypatch):

    from types import SimpleNamespace

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=None)
        ]
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: fake_response
            )
        )
    )

    monkeypatch.setattr(
        rag,
        "groq_client",
        fake_client
    )

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer(
        "What is a primary key?",
        chunks
    )

    assert answer == "The model returned an empty answer."


def test_generate_answer_handles_empty_text(monkeypatch):

    from types import SimpleNamespace

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="   ")
            )
        ]
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: fake_response
            )
        )
    )

    monkeypatch.setattr(
        rag,
        "groq_client",
        fake_client
    )

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer(
        "What is a primary key?",
        chunks
    )

    assert answer == "The model returned an empty answer."



def test_generate_answer_propagates_groq_api_errors(monkeypatch):

    import pytest
    from types import SimpleNamespace

    def fake_create(**kwargs):
        raise RuntimeError("Groq API unavailable")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=fake_create
            )
        )
    )

    monkeypatch.setattr(
        rag,
        "groq_client",
        fake_client
    )

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "text": "A primary key uniquely identifies each row."
        }
    ]

    with pytest.raises(
        RuntimeError,
        match="Groq API unavailable"
    ):
        rag.generate_answer(
            "What is a primary key?",
            chunks
        )






