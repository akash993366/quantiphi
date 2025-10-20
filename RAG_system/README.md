# RAG System with LangChain, Chroma, and HuggingFace

This project implements a Retrieval-Augmented Generation (RAG) system that uses a local PDF file as a knowledge source. It leverages LangChain for pipeline orchestration, Chroma for in-memory vector storage, and HuggingFace models for embeddings and language generation.

## Project structure

- `indexing.py` - Loads the PDF, extracts pages 19-68, splits text into chunks, creates embeddings, and builds a Chroma vector store.
- `retrieval.py` - Creates a RetrievalQA chain using the vector store and LLM.
- `generation.py` - Loads a HuggingFace model and wraps it as a LangChain `HuggingFacePipeline`.
- `main.py` - Orchestrates indexing, LLM loading, and runs a test query.
- `pyproject.toml` - Poetry manifest with dependencies.
- `README.md` - This file.

## Installation

This project uses Poetry for dependency management.

1.  **Install Poetry:**

    If you don't have Poetry installed, follow the instructions on the [official Poetry website](https://python-poetry.org/docs/#installation).

2.  **Clone the repository:**

    ```bash
    git clone <repository-url>
    cd <repository-name>
    ```

3.  **Create a virtual environment and install dependencies:**

    Poetry will automatically create a virtual environment and install the packages listed in `pyproject.toml`.

    ```bash
    poetry install
    ```

    This will install all the necessary packages, including:
    - `langchain`
    - `torch`
    - `sentence-transformers`
    - `pypdf`
    - `chromadb`
    - `accelerate`
    - `bitsandbytes`
    - `transformers`

4.  **Place the PDF file:**

    Place `ConceptsofBiology-WEB.pdf` in the parent directory of `RAG_system` (so it is at `../ConceptsofBiology-WEB.pdf` relative to `main.py`).

## Usage

To run the RAG system, execute the main script:

```bash
poetry run python main.py
```

The script will:
1. Load the `ConceptsofBiology-WEB.pdf` file.
2. Extract text from pages 19 to 68.
3. Split the text into chunks.
4. Generate embeddings and store them in a Chroma vector database.
5. Prompt you for a question.
6. Retrieve relevant context and generate an answer using a HuggingFace language model.

## Running

Run the main script which will index the PDF and run a test query:

```powershell
poetry run python main.py
```

Notes:
- The script extracts pages 19-68 (Chapter 1 and 2) and uses `sentence-transformers/all-MiniLM-L6-v2` for embeddings.
- By default the LLM attempts to load `tiiuae/falcon-7b-instruct`. Set the `HF_MODEL_ID` environment variable to change the model.
- Large models may require a machine with a capable GPU, or you can let the code fall back to a small local model for testing.
