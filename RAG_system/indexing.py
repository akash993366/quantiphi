def create_and_persist_vector_store(
    pdf_path="ConceptsofBiology-WEB.pdf",
    persist_directory="chroma_db",
    chunk_size=1000,
    chunk_overlap=100,
    embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
):
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()[18:68]

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    texts = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    vectorstore = Chroma.from_documents(
        texts,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    vectorstore.persist()
    return vectorstore


def load_vector_store(
    persist_directory="chroma_db",
    embedding_model_name="sentence-transformers/all-MiniLM-L6-v2",
):
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)

    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings
    )
    return vectorstore


if __name__ == "__main__":
    print("Indexing PDF (pages 19-68) and persisting vectorstore to 'chroma_db'...")
    vs = create_and_persist_vector_store()
    print("Done. Persisted to 'chroma_db'.")
