import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def load_pdf(path):
    print(f"Loading PDF: {path}")
    loader = PyPDFLoader(path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages")
    return documents

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks")
    return chunks

def create_vectorstore(chunks):
    print("Creating embeddings... (first time takes 1-2 mins)")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    print("Vector store created!")
    return vectorstore

def create_chain(vectorstore):
    llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.
If you don't know, say you don't know.

Context: {context}

Question: {question}
""")

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

def main():
    pdf_path = "docs/sample.pdf"

    if not os.path.exists(pdf_path):
        print("ERROR: No PDF found in docs/ folder!")
        print("Add any PDF named sample.pdf inside the docs/ folder")
        return

    documents = load_pdf(pdf_path)
    chunks = split_documents(documents)
    vectorstore = create_vectorstore(chunks)
    chain = create_chain(vectorstore)

    print("\n--- AI Document Assistant Ready ---")
    print("Type your question. Type 'exit' to quit.\n")

    while True:
        question = input("Your question: ")
        if question.lower() == "exit":
            break
        answer = chain.invoke(question)
        print(f"\nAnswer: {answer}\n")

if __name__ == "__main__":
    main()