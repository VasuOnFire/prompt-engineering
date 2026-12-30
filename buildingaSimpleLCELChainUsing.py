from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


# Create Ollama LLM
llm = ChatOllama(
    model="qwen3:4b",
    temperature=0
)


# Create prompt template
prompt = ChatPromptTemplate.from_template(
    """
Explain the following topic in simple words
for a college student.

Topic:
{topic}
"""
)


# Create LangChain chain
chain = prompt | llm


# Get topic from user
topic = input("Enter a topic: ")


# Run the chain
response = chain.invoke({
    "topic": topic
})


# Display response
print("\n==============================")
print("OLLAMA RESPONSE")
print("==============================")

print(response.content)
