
from app import split_into_chunks, cosine_similarity


# Test 1: Check whether text is split correctly
def test_split_into_chunks():
    pages = [
        {
            "page": 1,
            "filename": "notes.txt",
            "text": "Python is a programming language."
        }
    ]

    chunks = split_into_chunks(pages)

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Python is a programming language."
    assert chunks[0]["page"] == 1
    assert chunks[0]["filename"] == "notes.txt"


# Test 2: Check whether overlapping text exists between chunks
def test_chunk_overlap():
    text = "word " * 400

    pages = [
        {
            "page": 1,
            "filename": "notes.txt",
            "text": text
        }
    ]

    chunks = split_into_chunks(pages)

    assert len(chunks) > 1
    assert chunks[0]["text"][-100:] in chunks[1]["text"]


# Test 3: Identical vectors should have similarity 1.0
def test_cosine_similarity_identical_vectors():
    result = cosine_similarity([1, 0], [1, 0])

    assert result == 1.0


# Test 4: Orthogonal vectors should have similarity 0.0
def test_cosine_similarity_orthogonal_vectors():
    result = cosine_similarity([1, 0], [0, 1])

    assert result == 0.0


# Test 5: Zero vector should return similarity 0.0
def test_cosine_similarity_zero_vector():
    result = cosine_similarity([0, 0], [1, 0])

    assert result == 0.0
