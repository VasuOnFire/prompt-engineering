import os
import sys
import hashlib
from pathlib import Path
from typing import List, Dict, Tuple

import ollama
import chromadb

from pypdf import PdfReader
from docx import Document


# ============================================================
# CONFIGURATION
# ============================================================

OLLAMA_MODEL = "llama3.2"
EMBEDDING_MODEL = "nomic-embed-text"

DOCUMENTS_DIRECTORY = "./documents"
CHROMA_DIRECTORY = "./chroma_db"

COLLECTION_NAME = "local_rag_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

TOP_K = 5


# ============================================================
# INITIALIZE CHROMADB
# ============================================================

print("\nInitializing ChromaDB...")

chroma_client = chromadb.PersistentClient(
    path=CHROMA_DIRECTORY
)

collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={
        "description": "Local Ollama RAG document collection"
    }
)

print("ChromaDB initialized.")


# ============================================================
# CHECK OLLAMA
# ============================================================

def check_ollama():
    """
    Check whether Ollama is running and required models exist.
    """

    try:
        models = ollama.list()

        model_names = []

        for model in models["models"]:
            name = model["name"]
            model_names.append(name)

        print("\nAvailable Ollama models:")

        for name in model_names:
            print("  -", name)

        llm_available = any(
            OLLAMA_MODEL in name
            for name in model_names
        )

        embedding_available = any(
            EMBEDDING_MODEL in name
            for name in model_names
        )

        if not llm_available:
            print(
                f"\nWARNING: {OLLAMA_MODEL} was not found."
            )

        if not embedding_available:
            print(
                f"WARNING: {EMBEDDING_MODEL} was not found."
            )

    except Exception as e:

        print("\nCould not connect to Ollama.")
        print("Make sure Ollama is running.")
        print("Error:", e)

        sys.exit(1)


# ============================================================
# FILE HASH
# ============================================================

def get_file_hash(file_path: str) -> str:
    """
    Generate a unique hash for a file.

    This allows us to identify documents uniquely.
    """

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        while True:

            data = file.read(1024 * 1024)

            if not data:
                break

            sha256.update(data)

    return sha256.hexdigest()


# ============================================================
# LOAD TXT / MD
# ============================================================

def load_text_file(file_path: str) -> str:

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            return file.read()

    except UnicodeDecodeError:

        with open(
            file_path,
            "r",
            encoding="latin-1"
        ) as file:

            return file.read()


# ============================================================
# LOAD PDF
# ============================================================

def load_pdf(file_path: str) -> str:

    text = []

    reader = PdfReader(file_path)

    for page_number, page in enumerate(
        reader.pages,
        start=1
    ):

        try:

            page_text = page.extract_text()

            if page_text:

                text.append(
                    f"\n[Page {page_number}]\n"
                )

                text.append(page_text)

        except Exception as e:

            print(
                f"Could not read page "
                f"{page_number}: {e}"
            )

    return "\n".join(text)


# ============================================================
# LOAD DOCX
# ============================================================

def load_docx(file_path: str) -> str:

    document = Document(file_path)

    paragraphs = []

    for paragraph in document.paragraphs:

        text = paragraph.text.strip()

        if text:

            paragraphs.append(text)

    return "\n".join(paragraphs)


# ============================================================
# UNIVERSAL DOCUMENT LOADER
# ============================================================

def load_document(file_path: str) -> str:

    extension = (
        Path(file_path)
        .suffix
        .lower()
    )

    print(
        f"Loading: {file_path}"
    )

    if extension == ".txt":

        return load_text_file(file_path)

    elif extension == ".md":

        return load_text_file(file_path)

    elif extension == ".pdf":

        return load_pdf(file_path)

    elif extension == ".docx":

        return load_docx(file_path)

    else:

        raise ValueError(
            f"Unsupported file type: {extension}"
        )


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text: str) -> str:

    # Normalize new lines

    text = text.replace(
        "\r\n",
        "\n"
    )

    text = text.replace(
        "\r",
        "\n"
    )

    # Remove excessive spaces

    lines = []

    for line in text.split("\n"):

        line = " ".join(
            line.split()
        )

        if line:

            lines.append(line)

    return "\n".join(lines)


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> List[str]:

    if not text:

        return []

    chunks = []

    start = 0

    text_length = len(text)

    while start < text_length:

        end = start + chunk_size

        chunk = text[start:end]

        # Try to end chunks at a natural boundary

        if end < text_length:

            last_period = chunk.rfind(".")

            last_newline = chunk.rfind("\n")

            last_space = chunk.rfind(" ")

            boundary = max(
                last_period,
                last_newline,
                last_space
            )

            if boundary > chunk_size * 0.5:

                end = start + boundary + 1

                chunk = text[start:end]

        chunk = chunk.strip()

        if chunk:

            chunks.append(chunk)

        next_start = end - overlap

        if next_start <= start:

            next_start = end

        start = next_start

    return chunks


# ============================================================
# OLLAMA EMBEDDING
# ============================================================

def create_embedding(text: str) -> List[float]:

    response = ollama.embeddings(
        model=EMBEDDING_MODEL,
        prompt=text
    )

    return response["embedding"]


# ============================================================
# ADD DOCUMENT TO VECTOR DATABASE
# ============================================================

def index_document(file_path: str):

    print(
        f"\nIndexing document: {file_path}"
    )

    try:

        document_text = load_document(
            file_path
        )

    except Exception as e:

        print(
            f"Error loading document: {e}"
        )

        return

    document_text = clean_text(
        document_text
    )

    if not document_text:

        print("Document contains no text.")

        return

    file_hash = get_file_hash(
        file_path
    )

    chunks = split_text(
        document_text
    )

    print(
        f"Created {len(chunks)} chunks."
    )

    ids = []

    documents = []

    embeddings = []

    metadatas = []

    for index, chunk in enumerate(chunks):

        chunk_id = (
            f"{file_hash}_{index}"
        )

        print(
            f"Creating embedding "
            f"{index + 1}/{len(chunks)}..."
        )

        try:

            embedding = create_embedding(
                chunk
            )

        except Exception as e:

            print(
                "Embedding error:",
                e
            )

            continue

        ids.append(chunk_id)

        documents.append(chunk)

        embeddings.append(embedding)

        metadatas.append(
            {
                "source": os.path.basename(
                    file_path
                ),
                "path": os.path.abspath(
                    file_path
                ),
                "chunk": index,
                "file_hash": file_hash
            }
        )

    if not ids:

        print(
            "No chunks were indexed."
        )

        return

    # Remove old version of the same file

    try:

        collection.delete(
            where={
                "file_hash": file_hash
            }
        )

    except Exception:
        pass

    # Add new vectors

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(
        f"Successfully indexed "
        f"{len(ids)} chunks."
    )


# ============================================================
# INDEX ALL DOCUMENTS
# ============================================================

def index_all_documents():

    directory = Path(
        DOCUMENTS_DIRECTORY
    )

    if not directory.exists():

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        print(
            f"\nCreated directory: "
            f"{DOCUMENTS_DIRECTORY}"
        )

        print(
            "Put PDF, DOCX, TXT, or MD files "
            "inside this directory."
        )

        return

    supported_extensions = {
        ".pdf",
        ".docx",
        ".txt",
        ".md"
    }

    files = [
        file
        for file in directory.rglob("*")
        if file.is_file()
        and file.suffix.lower()
        in supported_extensions
    ]

    if not files:

        print(
            "\nNo documents found."
        )

        print(
            f"Add documents to: "
            f"{DOCUMENTS_DIRECTORY}"
        )

        return

    print(
        f"\nFound {len(files)} documents."
    )

    for file in files:

        index_document(
            str(file)
        )


# ============================================================
# SEARCH VECTOR DATABASE
# ============================================================

def search_documents(
    query: str,
    top_k: int = TOP_K
) -> List[Dict]:

    print(
        "\nCreating query embedding..."
    )

    query_embedding = create_embedding(
        query
    )

    print(
        "Searching vector database..."
    )

    results = collection.query(
        query_embeddings=[
            query_embedding
        ],
        n_results=top_k,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = []

    if not results["documents"]:

        return retrieved_documents

    documents = results["documents"][0]

    metadatas = results["metadatas"][0]

    distances = results["distances"][0]

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        retrieved_documents.append(
            {
                "text": document,
                "source": metadata["source"],
                "path": metadata["path"],
                "chunk": metadata["chunk"],
                "distance": distance
            }
        )

    return retrieved_documents


# ============================================================
# BUILD RAG CONTEXT
# ============================================================

def build_context(
    documents: List[Dict]
) -> str:

    context_parts = []

    for index, document in enumerate(
        documents,
        start=1
    ):

        source = document["source"]

        chunk = document["chunk"]

        text = document["text"]

        context_parts.append(
            f"""
--- SOURCE {index} ---
File: {source}
Chunk: {chunk}

{text}

--- END SOURCE {index} ---
"""
        )

    return "\n".join(
        context_parts
    )


# ============================================================
# GENERATE ANSWER WITH OLLAMA
# ============================================================

def generate_answer(
    question: str,
    retrieved_documents: List[Dict]
) -> str:

    if not retrieved_documents:

        return (
            "I could not find relevant "
            "information in the documents."
        )

    context = build_context(
        retrieved_documents
    )

    system_prompt = """
You are a document question-answering
assistant.

Your job is to answer questions using
ONLY the context provided by the
retrieval system.

Rules:

1. Use the supplied context as your
   primary source of truth.

2. Do not invent facts.

3. Do not hallucinate information.

4. If the answer cannot be found in
   the context, clearly say:
   "I could not find this information
   in the provided documents."

5. Give a clear and useful answer.

6. When possible, mention the source
   file that supports your answer.

7. If multiple documents contain
   relevant information, combine them
   carefully.

8. Distinguish between information
   explicitly stated in the documents
   and reasonable conclusions.

9. Never pretend that information is
   present when it is not.

10. Answer in the same language as
    the user's question whenever
    possible.
"""

    user_prompt = f"""
Use the following retrieved documents
to answer the user's question.

================ CONTEXT ================

{context}

============== END CONTEXT ==============

USER QUESTION:

{question}

ANSWER:
"""

    print(
        "\nAsking Ollama..."
    )

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        options={
            "temperature": 0.2
        }
    )

    return response["message"]["content"]


# ============================================================
# DISPLAY SOURCES
# ============================================================

def display_sources(
    documents: List[Dict]
):

    if not documents:

        return

    print(
        "\n"
        + "=" * 70
    )

    print("SOURCES")

    print(
        "=" * 70
    )

    seen = set()

    for document in documents:

        key = (
            document["source"],
            document["chunk"]
        )

        if key in seen:

            continue

        seen.add(key)

        print(
            f"\nFile: {document['source']}"
        )

        print(
            f"Chunk: {document['chunk']}"
        )

        print(
            f"Distance: "
            f"{document['distance']:.4f}"
        )


# ============================================================
# ASK QUESTION
# ============================================================

def ask_question(question: str):

    if not question.strip():

        return

    try:

        documents = search_documents(
            question,
            TOP_K
        )

        answer = generate_answer(
            question,
            documents
        )

        print(
            "\n"
            + "=" * 70
        )

        print("ANSWER")

        print(
            "=" * 70
        )

        print(answer)

        display_sources(
            documents
        )

    except Exception as e:

        print(
            "\nError while answering:"
        )

        print(e)


# ============================================================
# INTERACTIVE CHAT
# ============================================================

def chat():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "LOCAL OLLAMA RAG ASSISTANT"
    )

    print(
        "=" * 70
    )

    print(
        "\nAsk questions about your documents."
    )

    print(
        "Type 'exit' or 'quit' to stop."
    )

    print(
        "Type 'stats' to see database statistics."
    )

    print(
        "Type 'reindex' to index documents again."
    )

    while True:

        print()

        question = input(
            "You: "
        ).strip()

        if not question:

            continue

        if question.lower() in {
            "exit",
            "quit",
            "q"
        }:

            print(
                "\nGoodbye!"
            )

            break

        if question.lower() == "stats":

            show_statistics()

            continue

        if question.lower() == "reindex":

            index_all_documents()

            continue

        ask_question(
            question
        )


# ============================================================
# DATABASE STATISTICS
# ============================================================

def show_statistics():

    try:

        count = collection.count()

        print(
            "\n"
            + "=" * 50
        )

        print("DATABASE STATISTICS")

        print(
            "=" * 50
        )

        print(
            f"Total chunks: {count}"
        )

        print(
            f"Collection: "
            f"{COLLECTION_NAME}"
        )

        print(
            f"Embedding model: "
            f"{EMBEDDING_MODEL}"
        )

        print(
            f"LLM: "
            f"{OLLAMA_MODEL}"
        )

    except Exception as e:

        print(
            "Could not retrieve statistics:",
            e
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "OLLAMA + CHROMADB RAG SYSTEM"
    )

    print(
        "=" * 70
    )

    check_ollama()

    # Make sure documents directory exists

    Path(
        DOCUMENTS_DIRECTORY
    ).mkdir(
        parents=True,
        exist_ok=True
    )

    # Index documents

    index_all_documents()

    # Show database status

    show_statistics()

    # Start chatbot

    chat()


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
