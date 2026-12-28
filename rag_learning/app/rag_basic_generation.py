from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.rag_basic_retreival import retrieve_chunks

# ---------------------------------------
# STEP 1: Initialize LLM
# ---------------------------------------

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

# ---------------------------------------
# STEP 2: Create Prompt Template
# ---------------------------------------

prompt = ChatPromptTemplate.from_template("""
You are an assistant answering questions about
SBI credit card policies.

Use only the information provided in the context.

If the answer is not available in the context,
say that you do not have enough information.

Context:
{context}

Question:
{question}

Provide a clear and accurate answer.
""")

# ---------------------------------------
# STEP 3: Generate Final Answer
# ---------------------------------------

def generate_answer(query: str):

    # Retrieve five relevant child chunks
    documents = retrieve_chunks(query)

    if not documents:
        return {
            "answer": "No relevant information found.",
            "sources": []
        }

    # Combine all retrieved chunks into one context
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Create the final prompt
    formatted_prompt = prompt.invoke({
        "context": context,
        "question": query
    })

    # Send prompt to LLM
    response = llm.invoke(formatted_prompt)

    # Extract generated answer
    answer = response.content

    # Collect source metadata
    sources = [
        document.metadata
        for document in documents
    ]

    return {
        "answer": answer,
        "sources": sources
    }

# ---------------------------------------
# STEP 4: Test
# ---------------------------------------

if __name__ == "__main__":

    user_query = (
        "What is the finance charge on an SBI credit card?"
    )

    result = generate_answer(user_query)

    print("\nUSER QUESTION:")
    print(user_query)

    print("\nFINAL ANSWER:")
    print(result["answer"])

    print("\nSOURCES:")
    for source in result["sources"]:
        print(source)
