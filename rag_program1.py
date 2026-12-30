# ============================================================
# RAG PROGRAM USING OLLAMA + FAISS
# ============================================================

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ollama Embeddings
from langchain_ollama import OllamaEmbeddings

# Ollama LLM
from langchain_ollama import ChatOllama

# FAISS Vector Database
from langchain_community.vectorstores import FAISS


# ============================================================
# STEP 1: DOCUMENT
# ============================================================

text = """
Sri Venkateswara College of Engineering and Technology
offers undergraduate and postgraduate engineering programs.

The Computer Science and Engineering department provides
education in programming, databases, artificial intelligence,
machine learning and computer networks.

Students participate in technical events, workshops,
hackathons and skill development programs.

The department provides laboratories for programming,
database management, artificial intelligence and networking.

Students learn various programming languages including
Python, Java and C++.

The college encourages students to participate in projects,
internships, technical competitions and research activities.

The Computer Science department focuses on developing
technical knowledge, problem-solving skills and practical
experience among students.

Artificial intelligence and machine learning are important
areas of study in the department.

Database management systems teach students about data,
tables, SQL, normalization and database design.

Computer networks teach students about communication,
network protocols, network security and distributed systems.
"""


# ============================================================
# STEP 2: CREATE DOCUMENT
# ============================================================

documents = [
    Document(
        page_content=text,
        metadata={
            "source": "college_information.txt"
        }
    )
]


print("=" * 70)
print("RAG USING OLLAMA")
print("=" * 70)


# ============================================================
# STEP 3: TEXT SPLITTING
# ============================================================

print("\nSplitting document into chunks...")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=40
)


chunks = splitter.split_documents(
    documents
)


print(
    "Number of chunks:",
    len(chunks)
)


# ============================================================
# STEP 4: DISPLAY CHUNKS
# ============================================================

print("\n" + "=" * 70)
print("DOCUMENT CHUNKS")
print("=" * 70)


for i, chunk in enumerate(
    chunks,
    start=1
):

    print(
        f"\n--- Chunk {i} ---"
    )

    print(
        chunk.page_content
    )


# ============================================================
# STEP 5: OLLAMA EMBEDDINGS
# ============================================================

print("\n" + "=" * 70)
print("CREATING OLLAMA EMBEDDINGS")
print("=" * 70)


embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# ============================================================
# STEP 6: CREATE FAISS VECTOR DATABASE
# ============================================================

print("\nCreating FAISS vector database...")


vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)


print(
    "Vector store created successfully."
)


# ============================================================
# STEP 7: SAVE VECTOR DATABASE
# ============================================================

vectorstore.save_local(
    "faiss_index"
)


print(
    "FAISS vector database saved."
)


# ============================================================
# STEP 8: CREATE RETRIEVER
# ============================================================

retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 2
    }
)


# ============================================================
# STEP 9: OLLAMA LANGUAGE MODEL
# ============================================================

print("\nLoading Ollama language model...")


llm = ChatOllama(
    model="llama3.2",
    temperature=0
)


# ============================================================
# STEP 10: RAG FUNCTION
# ============================================================

def ask_rag(query):

    print("\n" + "=" * 70)
    print("USER QUESTION")
    print("=" * 70)

    print(query)


    # --------------------------------------------------------
    # RETRIEVAL
    # --------------------------------------------------------

    print("\nSearching vector database...")


    results = retriever.invoke(
        query
    )


    # --------------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RETRIEVED RESULTS")
    print("=" * 70)


    for i, doc in enumerate(
        results,
        start=1
    ):

        print(
            f"\n--- Result {i} ---"
        )

        print(
            doc.page_content
        )


    # --------------------------------------------------------
    # CREATE CONTEXT
    # --------------------------------------------------------

    context = "\n\n".join(
        doc.page_content
        for doc in results
    )


    # --------------------------------------------------------
    # RAG PROMPT
    # --------------------------------------------------------

    prompt = f"""
You are a helpful RAG question-answering assistant.

Answer the user's question using ONLY the
information provided in the context.

Do not use outside information.

Do not make up facts.

If the answer is not available in the context,
say:

"I could not find the answer in the provided document."

CONTEXT:
--------------------------------------------------

{context}

--------------------------------------------------

QUESTION:
{query}

ANSWER:
"""


    # --------------------------------------------------------
    # SEND PROMPT TO OLLAMA
    # --------------------------------------------------------

    print(
        "\nGenerating answer using Ollama..."
    )


    response = llm.invoke(
        prompt
    )


    # --------------------------------------------------------
    # DISPLAY ANSWER
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL ANSWER")
    print("=" * 70)


    print(
        response.content
    )


    # --------------------------------------------------------
    # SOURCE
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("SOURCE")
    print("=" * 70)


    for i, doc in enumerate(
        results,
        start=1
    ):

        print(
            f"{i}. "
            f"{doc.metadata.get('source', 'Unknown')}"
        )


# ============================================================
# STEP 11: TEST QUERY
# ============================================================

query = "What subjects are taught in the CSE department?"

ask_rag(
    query
)


# ============================================================
# STEP 12: INTERACTIVE QUESTIONS
# ============================================================

print("\n" + "=" * 70)
print("INTERACTIVE RAG")
print("=" * 70)

print(
    "You can now ask questions about the document."
)

print(
    "Type 'exit' to stop."
)


while True:

    user_query = input(
        "\nAsk a question: "
    )


    if user_query.lower().strip() in [
        "exit",
        "quit"
    ]:

        print(
            "\nRAG program stopped."
        )

        break


    if user_query.strip() == "":
        continue


    ask_rag(
        user_query
    )
    
