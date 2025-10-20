# Makefile for common tasks

.PHONY: env install index run clean info

# Create a local venv (uses the system python 'py -3' on Windows)
env:
	py -3 -m venv .venv
	.venv\Scripts\python.exe -m pip install --upgrade pip

# Install dependencies using Poetry (run this from RAG_system)
install:
	poetry install

# Index the PDF and persist the vectorstore
index:
	poetry run python indexing.py

# Run the main generation script (assumes vectorstore already indexed)
run:
	poetry run python main.py

# Clean artifacts
clean:
	rmdir /s /q chroma_db || echo "no chroma_db"
	rmdir /s /q .venv || echo "no .venv"

# Print info about environment
info:
	@echo "Python (poetry env):"; poetry run python -V || echo "no poetry env"
	@echo "Poetry virtualenv:"; poetry env info -p || echo "no poetry venv"
