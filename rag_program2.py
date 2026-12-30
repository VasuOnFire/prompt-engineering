"""
Unit 4 - Program 3
Retrieval-Augmented Generation (RAG)
using Ollama, LangChain, LCEL and FAISS.

LOCAL / OFFLINE VERSION

LLM:
    llama3.2

Embedding:
    nomic-embed-text

Vector Database:
    FAISS
"""

from pathlib import Path
import sys

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS


# ============================================================
# 1. BASIC SETUP
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DOCUMENTS_DIR = BASE_DIR / "unit4_documents"

LLM_MODEL = "llama3.2"
EMBEDDING_MODEL = "nomic-embed-text"


print("\n============================================")
print(" UNIT 4 - PROGRAM 3 : OLLAMA RAG + FAISS")
print("============================================")
print("Program folder :", BASE_DIR)
print("Documents      :", DOCUMENTS_DIR)
print("LLM model      :", LLM_MODEL)
print("Embedding      :", EMBEDDING_MODEL)


# ============================================================
# 2. CHECK DOCUMENT FOLDER
# ============================================================

print("\n[1] Loading documents...")

if not DOCUMENTS_DIR.exists():
    print("\nERROR: The folder 'unit4_documents' does not exist.")
    print("Create this folder here:")
    print(DOCUMENTS_DIR)
    print("\nThen place your .txt lecture documents inside it.")
    sys.exit(1)


txt_files = sorted(DOCUMENTS_DIR.glob("*.txt"))

if not txt_files:
    print("\nERROR: No .txt files were found.")
    print("Expected location:")
    print(DOCUMENTS_DIR)
    print("\nExample:")
    print(DOCUMENTS_DIR / "document1.txt")
    print(DOCUMENTS_DIR / "document2.txt")
    sys.exit(1)


documents = []


for file_path in txt_files:

    try:
        text = file_path.read_text(encoding="utf-8").strip()

    except UnicodeDecodeError:
        print(
            f"WARNING: Could not read UTF-8 file: "
            f"{file_path.name}"
        )
        continue

    except OSError as exc:
        print(
            f"WARNING: Could not read "
            f"{file_path.name}: {exc}"
        )
        continue

    if not text:
        print(
            f"WARNING: Empty document skipped: "
            f"{file_path.name}"
        )
        continue

    documents.append(
        Document(
            page_content=text,
            metadata={
                "source": file_path.name
            }
        )
    )


print("Documents found :", len(txt_files))
print("Documents loaded:", len(documents))


if not documents:
    print("\nERROR: No readable text documents were loaded.")
    sys.exit(1)


print("\nLoaded files:")

for doc in documents:
    print(" -", doc.metadata["source"])


# ============================================================
# 3. SPLIT DOCUMENTS INTO CHUNKS
# ============================================================

print("\n[2] Splitting documents into chunks...")


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


chunks = text_splitter.split_documents(documents)


print("Chunks created:", len(chunks))


if not chunks:
    print("\nERROR: No chunks were created.")
    sys.exit(1)


# ============================================================
# 4. CREATE OLLAMA EMBEDDINGS
# ============================================================

print("\n[3] Creating Ollama embeddings...")
print(
    "Embedding model:",
    EMBEDDING_MODEL
)

try:

    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL
    )

    # Test Ollama embedding connection
    test_vector = embeddings.embed_query(
        "test"
    )

    print(
        "Embedding dimension:",
        len(test_vector)
    )

except Exception as exc:

    print(
        "\nERROR: Ollama embedding initialization failed."
    )

    print("Details:", exc)

    print("\nCheck:")
    print("1. Ollama is installed.")
    print("2. Ollama is running.")
    print(
        f"3. Run: ollama pull {EMBEDDING_MODEL}"
    )

    sys.exit(1)


# ============================================================
# 5. CREATE FAISS VECTOR STORE
# ============================================================

print("\n[4] Creating FAISS vector store...")


try:

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

except Exception as exc:

    print(
        "\nERROR: FAISS vector store creation failed."
    )

    print("Details:", exc)

    print("\nTry:")
    print(
        "pip install -U "
        "langchain-community faiss-cpu"
    )

    sys.exit(1)


print(
    "FAISS vector store created successfully."
)


# ============================================================
# 6. CREATE RETRIEVER
# ============================================================

print("\n[5] Creating retriever...")


retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 2
    }
)


print("Retriever ready.")
print("Top K = 2")


# ============================================================
# 7. CREATE OLLAMA LLM
# ============================================================

print("\n[6] Initializing Ollama LLM...")


try:

    llm = ChatOllama(
        model=LLM_MODEL,
        temperature=0
    )

except Exception as exc:

    print(
        "\nERROR: Ollama LLM initialization failed."
    )

    print("Details:", exc)

    print("\nCheck:")
    print("1. Ollama is installed.")
    print("2. Ollama is running.")
    print(
        f"3. Run: ollama pull {LLM_MODEL}"
    )

    sys.exit(1)


print(
    "Ollama model:",
    LLM_MODEL
)


# ============================================================
# 8. RAG PROMPT
# ============================================================

prompt = ChatPromptTemplate.from_template(
    """
You are a helpful college teaching assistant.

Answer the question using ONLY the information
provided in the retrieved context.

If the answer cannot be found in the context,
respond exactly:

The information is not available in the documents.

Context:
{context}

Question:
{question}

Answer:
"""
)


# ============================================================
# 9. FORMAT RETRIEVED DOCUMENTS
# ============================================================

def format_docs(docs):

    if not docs:
        return (
            "No relevant documents were retrieved."
        )

    return "\n\n".join(
        f"Source: "
        f"{doc.metadata.get('source', 'Unknown')}\n"
        f"{doc.page_content}"
        for doc in docs
    )


# ============================================================
# 10. BUILD LCEL RAG CHAIN
# ============================================================

print("\n[7] Building LCEL RAG chain...")


rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)


print("LCEL RAG chain ready.")


# ============================================================
# 11. USER QUERY
# ============================================================

print("\n============================================")
print("Ask a question about your Unit 4 documents")
print("Type 'exit' to quit.")
print("============================================")


while True:

    try:

        query = input(
            "\nEnter your question: "
        ).strip()

    except (KeyboardInterrupt, EOFError):

        print("\nProgram terminated.")
        break


    if not query:

        print(
            "Please enter a question."
        )

        continue


    if query.lower() in {
        "exit",
        "quit",
        "q"
    }:

        print("Goodbye!")
        break


    # ========================================================
    # 12. RUN RAG
    # ========================================================

    try:

        rag_response = rag_chain.invoke(
            query
        )

    except Exception as exc:

        print(
            "\nERROR while running RAG:"
        )

        print(exc)

        continue


    print("\n============================================")
    print(" OLLAMA RAG ANSWER")
    print("============================================")

    print(
        rag_response.content
    )


    # ========================================================
    # 13. SHOW RETRIEVED CONTEXT
    # ========================================================

    try:

        retrieved_docs = retriever.invoke(
            query
        )

    except Exception as exc:

        print(
            "\nCould not retrieve context:",
            exc
        )

        continue


    print("\n============================================")
    print(" RETRIEVED CONTEXT")
    print("============================================")


    if not retrieved_docs:

        print(
            "No documents retrieved."
        )

    else:

        for i, doc in enumerate(
            retrieved_docs,
            start=1
        ):

            print(
                f"\nDocument {i}"
            )

            print(
                "--------------------------------------------"
            )

            print(
                "Source:",
                doc.metadata.get(
                    "source",
                    "Unknown"
                )
            )

            print("Content:")

            print(
                doc.page_content
            )


    # ========================================================
    # 14. NORMAL OLLAMA COMPARISON
    # ========================================================

    normal_prompt = (
        ChatPromptTemplate.from_template(
            """
Answer the following question:

{question}
"""
        )
    )


    normal_chain = (
        normal_prompt
        | llm
    )


    try:

        normal_response = (
            normal_chain.invoke(
                {
                    "question": query
                }
            )
        )

    except Exception as exc:

        print(
            "\nCould not generate "
            "normal Ollama answer:",
            exc
        )

        continue


    print("\n============================================")
    print(" NORMAL OLLAMA ANSWER")
    print("============================================")

    print(
        normal_response.content
    )


    # ========================================================
    # 15. COMPARISON
    # ========================================================

    print("\n============================================")
    print(" COMPARISON")
    print("============================================")

    print(
        """
Normal Ollama:
Uses the Ollama model's general
knowledge.

Ollama RAG:
First retrieves relevant information
from the provided Unit 4 documents
and then generates the answer using
that retrieved context.

Main RAG flow:

Documents
    ↓
Text Splitting
    ↓
Ollama Embeddings
    ↓
FAISS Vector Store
    ↓
Retriever
    ↓
Relevant Context
    ↓
LCEL Prompt
    ↓
Ollama llama3.2
    ↓
Answer
"""
    )


print("\nProgram finished.")
