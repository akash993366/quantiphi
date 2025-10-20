from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from main import main as process_query

app = FastAPI(title="RAG System API")

class Question(BaseModel):
    """Request model for question answering endpoint."""
    question: str

@app.post("/ask", response_class=PlainTextResponse)
async def ask_question(question: Question):
    """
    Ask a question to the RAG system.
    Returns plain text answer without JSON formatting.
    """
    try:
        # Process the query and get the answer
        answer = process_query(question.question)
        return answer
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Optionally add a health check endpoint
@app.get("/health")
async def health_check():
    """
    Check if the API is running.
    """
    return {"status": "healthy"}
