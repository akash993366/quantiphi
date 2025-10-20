from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


def get_retriever(vectorstore, k: int = 5):
    """
    Create a LangChain retriever for similarity search.
    
    Args:
        vectorstore: The vector store containing the document embeddings
        k (int): Number of most similar documents to retrieve
        
    Returns:
        A configured retriever that can fetch similar documents
    """
    return vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": k})


def get_retrieval_qa_chain(llm, retriever):
    """
    Creates a LangChain RAG (Retrieval Augmented Generation) chain.
    
    Args:
        llm: The language model to use for generating answers
        retriever: The retriever to use for fetching relevant documents
        
    Returns:
        A chain that combines document retrieval with question answering
    """
    template = """Answer the question using only the following context. Just return answer text
    If you don't know the answer based on the context, just say that you don't know.
    
    Context:
    {context}

    Question: {question}
    
    Answer:"""

    prompt = PromptTemplate.from_template(template)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def get_context(input_dict):
        # Use the retriever to get relevant documents using the LCEL interface
        docs = retriever.invoke(input_dict["question"])
        #print(len(docs), "documents retrieved.")
        return format_docs(docs)

    # Format the chain to handle prompt values
    chain = (
        {
            "context": get_context,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()  # Convert to clean string output
    )
    
    return chain
