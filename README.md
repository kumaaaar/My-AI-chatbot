# My AI Chatbot (Local RAG with Ollama and Streamlit)

A chatbot that runs fully on your own computer. Chat with a local language model, or attach PDF and TXT files and ask questions about them using Retrieval-Augmented Generation (RAG). No cloud API and no API key are needed.

## Features

- Chat with a local language model through Ollama.
- Attach one or more PDF or TXT files directly in the chat box.
- Text is extracted (page by page for PDFs) and split into overlapping chunks.
- Each chunk is turned into an embedding with `nomic-embed-text`.
- Your question is matched to the chunks with cosine similarity.
- Only chunks above a similarity threshold are sent to the model as context, and the answer shows which file and page it used.
- If nothing in your documents is relevant, the app says so instead of guessing.
- Conversation history is kept for the current browser session.

## Tech stack

| Part | Tool |
|---|---|
| Interface | Streamlit |
| Local LLM runtime | Ollama |
| Chat model | `llama3.2:1b` |
| Embedding model | `nomic-embed-text` |
| PDF reading | pypdf |
| Tests | pytest |

## How RAG works in this project

1. You attach a PDF or TXT file.
2. `extract_pages()` reads its text.
3. `split_into_chunks()` cuts the text into chunks of 900 characters with 150 characters of overlap, preferring to break at a space.
4. `embed_texts()` converts every chunk into a vector with `nomic-embed-text`. Results are cached by Streamlit.
5. When you ask a question, it is embedded the same way and `cosine_similarity()` scores it against every chunk.
6. The top 3 chunks that score at least 0.40 are passed to `llama3.2:1b` together with your question.
7. The reply is shown with the retrieved sources (file name and page).

The settings `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` and `THRESHOLD` are at the top of `app.py`.

## Project structure

```
My-AI-chatbot/
├── app.py                 Streamlit app (the main project)
├── requirements.txt       Packages needed to run the app
├── requirements-dev.txt   Adds pytest for running the tests
├── pytest.ini             Test configuration
├── tests/
│   └── test_app.py        Unit tests for chunking and cosine similarity
└── examples/              Early learning scripts that led to the app
    ├── cli_chatbot.py       Terminal chatbot that saves history to a JSON file
    ├── simple_rag_demo.py   Minimal RAG on notes.txt in about 100 lines
    └── notes.txt            Sample text for the RAG demo
```

## Setup

You need Python 3 (developed on 3.14), [Ollama](https://ollama.com/download) installed and running, and Git.

1. Clone the repository:

   ```bash
   git clone https://github.com/kumaaaar/My-AI-chatbot.git
   cd My-AI-chatbot
   ```

2. Download the two models:

   ```bash
   ollama pull llama3.2:1b
   ollama pull nomic-embed-text
   ```

3. Create a virtual environment and install the dependencies:

   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   python -m streamlit run app.py
   ```

5. Open the local URL shown in the terminal (usually http://localhost:8501).

## Using it

- Type a message to chat normally.
- Click the attachment icon in the chat box to add PDF or TXT files, then ask questions about them. Use "Remove all documents" to go back to normal chat.
- Open "View retrieved sources" under an answer to see exactly which text was used.

## Run the tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The tests cover chunking and cosine similarity and do not need Ollama to be running.

## Examples

The `examples/` folder holds the two smaller programs I built while learning, before the Streamlit app. Run them from inside that folder because they read and write files in the current directory:

```bash
cd examples
python cli_chatbot.py        # type "exit" to quit, "clear" to reset the saved history
python simple_rag_demo.py    # ask a question about notes.txt
```

## Limitations

- Documents live in memory for the session and are not stored in a vector database, so they must be attached again after the page is restarted.
- Every chunk is compared with the question one by one. This is fine for a few documents, not for large collections.
- Scanned PDFs are not supported because there is no OCR.
- `llama3.2:1b` is a small model, so answers can be weak or wrong on complex questions.
- Retrieval quality has not been formally evaluated.

## Future improvements

- A persistent vector database such as ChromaDB
- Retrieval evaluation
- More tests, including document extraction
- More robust error handling
- A FastAPI backend
- Deployment options

## Author

[kumaaaar](https://github.com/kumaaaar)
