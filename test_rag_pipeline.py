
import rag_pipeline as rag
from types import SimpleNamespace


# --------------------------------------------------
# 1. TEST CONTEXT BUILDING
# --------------------------------------------------

def test_build_context_includes_document_information():

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    context = rag.build_context(chunks)

    assert "databases.txt" in context
    assert "A primary key uniquely identifies each row." in context
    assert "[S1]" in context


# --------------------------------------------------
# 2. TEST ANSWER GENERATION WITHOUT CHUNKS
# --------------------------------------------------

def test_generate_answer_without_chunks():

    answer = rag.generate_answer(
        "What is a primary key?",
        []
    )

    assert answer == "I don't know"


# --------------------------------------------------
# 3. TEST CHUNK RETRIEVAL
# --------------------------------------------------

def test_retrieve_chunks_returns_maximum_three(monkeypatch):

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
            "distances": [[0.10, 0.20, 0.30, 0.50, 0.60]]
        }
    )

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

    monkeypatch.setattr(
        rag.collection,
        "query",
        lambda **kwargs: {
            "ids": [chunk_ids],
            "distances": [[0.70, 0.75, 0.80, 0.85, 0.90]]
        }
    )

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

    monkeypatch.setattr(
        rag,
        "generate_answer",
        lambda query, chunks: (_ for _ in ()).throw(
            AssertionError("Groq should not be called.")
        )
    )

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


# --------------------------------------------------
# 4. TEST GROQ ANSWER GENERATION
# --------------------------------------------------


def test_generate_answer_uses_retrieved_context(monkeypatch):

    from types import SimpleNamespace

    calls = []

    responses = [
        # First response: generated answer
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "A primary key uniquely identifies "
                            "a row [S1]."
                        )
                    )
                )
            ]
        ),

        # Second response: verification result
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="SUPPORTED"
                    )
                )
            ]
        )
    ]

    def fake_create(**kwargs):

        calls.append(kwargs)

        return responses.pop(0)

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
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer(
        "What is a primary key?",
        chunks
    )

    assert answer == (
        "A primary key uniquely identifies a row [S1]."
    )

    # Confirm that two API calls happened.
    assert len(calls) == 2

    # Check the first call contains the question.
    assert "What is a primary key?" in (
        calls[0]["messages"][1]["content"]
    )

    # Check the second call contains the generated answer.
    assert "A primary key uniquely identifies" in (
        calls[1]["messages"][1]["content"]
    )

        # Confirm that the retrieved document context is included.
    assert "A primary key uniquely identifies each row." in (
        calls[0]["messages"][1]["content"]
    )

    assert "databases.txt" in (
        calls[0]["messages"][1]["content"]
    )


# --------------------------------------------------
# 5. TEST CITATION VALIDATION
# --------------------------------------------------

def test_validate_citations_accepts_valid_ids():

    chunks = [
        {"citation_id": "S1"},
        {"citation_id": "S2"}
    ]

    answer = (
        "Python is a programming language [S1]. "
        "Python supports AI development [S2]."
    )

    result = rag.validate_citations(
        answer,
        chunks
    )

    assert result == answer


def test_validate_citations_rejects_invalid_ids():

    chunks = [
        {"citation_id": "S1"},
        {"citation_id": "S2"}
    ]

    answer = (
        "Python is a programming language [S1]. "
        "Python supports AI development [S4]."
    )

    result = rag.validate_citations(
        answer,
        chunks
    )

    assert result == (
        "Unable to provide this answer because "
        "it contains invalid citation IDs: [S4]"
    )


def test_validate_citations_rejects_answer_without_citations():

    chunks = [
        {"citation_id": "S1"}
    ]

    answer = "The answer contains no citation."

    result = rag.validate_citations(
        answer,
        chunks
    )

    assert result == (
        "Unable to provide this answer because "
        "it does not contain any citation IDs."
    )


def test_validate_citations_accepts_exact_fallback():

    chunks = [
        {"citation_id": "S1"}
    ]

    answer = "I don't know"

    result = rag.validate_citations(
        answer,
        chunks
    )

    assert result == "I don't know"


# --------------------------------------------------
# 6. TEST SOURCE ATTRIBUTION
# --------------------------------------------------

def test_display_sources_shows_pdf_page(capsys):

    chunks = [
        {
            "citation_id": "S1",
            "source": "pdf_test_document.pdf",
            "chunk_index": 8,
            "page_label": "1"
        }
    ]

    answer = "The document explains embeddings [S1]."

    rag.display_sources(
        answer,
        chunks
    )

    output = capsys.readouterr().out

    assert "[S1]" in output
    assert "pdf_test_document.pdf" in output
    assert "Chunk: 8" in output
    assert "Page: 1" in output


def test_display_sources_does_not_show_fake_txt_page(capsys):

    chunks = [
        {
            "citation_id": "S1",
            "source": "python_basics.txt",
            "chunk_index": 10,
            "page_label": None
        }
    ]

    answer = "Python is a programming language [S1]."

    rag.display_sources(
        answer,
        chunks
    )

    output = capsys.readouterr().out

    assert "python_basics.txt" in output
    assert "Chunk: 10" in output
    assert "Page:" not in output


# --------------------------------------------------
# 7. TEST TOKENIZATION
# --------------------------------------------------

def test_tokenize_removes_common_stopwords():

    tokens = rag.tokenize(
        "What are the reasons for delivery delays?"
    )

    assert tokens == [
        "reasons",
        "delivery",
        "delays"
    ]


# --------------------------------------------------
# 8. TEST ANSWER SUPPORT VERIFICATION
# --------------------------------------------------

def test_verify_answer_support_accepts_supported_answer(monkeypatch):

    from types import SimpleNamespace

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="SUPPORTED"
                )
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
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    result = rag.verify_answer_support(
        "A primary key uniquely identifies a row [S1].",
        chunks
    )

    assert result is True


def test_verify_answer_support_rejects_unsupported_answer(monkeypatch):

    from types import SimpleNamespace

    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="UNSUPPORTED"
                )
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
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    result = rag.verify_answer_support(
        "A primary key was invented in 1990 [S1].",
        chunks
    )

    assert result is False


def test_verify_answer_support_handles_api_error(monkeypatch):

    def fake_create(**kwargs):
        raise RuntimeError("Groq verification failed")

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
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    result = rag.verify_answer_support(
        "A primary key uniquely identifies a row [S1].",
        chunks
    )

    assert result is False


def test_generate_answer_abstains_when_verification_fails(monkeypatch):

    from types import SimpleNamespace

    fake_responses = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="A primary key was invented in 1990 [S1]."
                    )
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="UNSUPPORTED"
                    )
                )
            ]
        )
    ]

    def fake_create(**kwargs):
        return fake_responses.pop(0)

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
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer(
        "When was the primary key invented?",
        chunks
    )

    assert answer == "I don't know"



# --------------------------------------------------
# ADDITIONAL TESTS FOR ANSWER GENERATION ERRORS
# --------------------------------------------------

def test_generate_answer_handles_empty_choices(monkeypatch):

    fake_response = SimpleNamespace(choices=[])

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: fake_response
            )
        )
    )

    monkeypatch.setattr(rag, "groq_client", fake_client)

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer("What is a primary key?", chunks)

    assert answer == "The model returned an empty answer."


def test_generate_answer_handles_missing_message(monkeypatch):

    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=None)]
    )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: fake_response
            )
        )
    )

    monkeypatch.setattr(rag, "groq_client", fake_client)

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer("What is a primary key?", chunks)

    assert answer == "The model returned an empty answer."


def test_generate_answer_handles_empty_text(monkeypatch):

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

    monkeypatch.setattr(rag, "groq_client", fake_client)

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    answer = rag.generate_answer("What is a primary key?", chunks)

    assert answer == "The model returned an empty answer."


def test_generate_answer_propagates_groq_api_errors(monkeypatch):

    import pytest

    def fake_create(**kwargs):
        raise RuntimeError("Groq API unavailable")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=fake_create
            )
        )
    )

    monkeypatch.setattr(rag, "groq_client", fake_client)

    chunks = [
        {
            "source": "databases.txt",
            "chunk_index": 5,
            "citation_id": "S1",
            "text": "A primary key uniquely identifies each row."
        }
    ]

    with pytest.raises(RuntimeError, match="Groq API unavailable"):
        rag.generate_answer("What is a primary key?", chunks)
