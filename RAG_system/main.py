from indexing import load_vector_store
from llm import create_llm
from retrieval import get_retriever, get_retrieval_qa_chain
import json


def main(query: str) -> str:
    """
    Process a question using the RAG system and return a clean text answer.
    
    Args:
        query (str): The question to be answered
        
    Returns:
        str: The answer to the question, with all formatting artifacts removed
    """
    # Load persisted vectorstore
    vectorstore = load_vector_store()

    # Create LLM
    llm = create_llm()

    # Create a top-k retriever (k=5)
    retriever = get_retriever(vectorstore, k=5)
    
    # Create the QA chain
    qa_chain = get_retrieval_qa_chain(llm, retriever)
    
    # Run the query and get the answer
    result = qa_chain.invoke({"question": query})
    
    # Handle various response formats
    if isinstance(result, dict):
        # Handle dictionary response
        if "answer" in result:
            result = result["answer"]
        else:
            result = str(result)
    elif isinstance(result, str):
        # Handle string response that might be JSON
        if result.startswith("{"):
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict) and "answer" in parsed:
                    result = parsed["answer"]
            except json.JSONDecodeError:
                pass
    
    # Clean up any remaining artifacts
    result = str(result).strip("'\"{}").strip()
    
    # Remove any remaining answer label if present
    for prefix in ['"answer":', "'answer':"]:
        if result.startswith(prefix):
            result = result.split(prefix, 1)[1].strip()
    
    # Final cleanup of quotes and whitespace
    result = result.strip("'\"").strip()
            
    return result


if __name__ == "__main__":
    import sys
    query = sys.argv[1] if len(sys.argv) > 1 else "What is carbon dating?"
    answer = main(query)
    print("\n--- ANSWER ---\n")
    print(answer)
