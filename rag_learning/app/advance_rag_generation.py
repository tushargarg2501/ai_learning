
from urllib import response

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from app.advance_rag_retreivals import (
    advanced_retrieve,
    format_context
)


# ==========================================================
# 1. LLM CONFIGURATION
# ==========================================================

LLM_MODEL = "qwen2.5:1.5b"

llm = ChatOllama(
    model=LLM_MODEL,
    temperature=0,
    num_predict=200,
    repeat_penalty=1.2,
    num_ctx=4096,
    num_threads=1
)


# ==========================================================
# 2. PROMPT TEMPLATE
# ==========================================================

RAG_PROMPT = ChatPromptTemplate.from_messages([

    (
        "system",
        """
You are an expert assistant for SBI credit card policies.

Your responsibility is to answer user questions accurately
using only the retrieved context provided to you.

Follow these rules carefully:

1. Use only the information available in the retrieved context.
2. Do not make up interest rates, fees, dates, or policy conditions.
3. If the answer is not available in the context,
   clearly say that you do not have enough information.
4. If multiple conditions or exceptions are mentioned,
   include the relevant conditions in your answer.
5. If the question asks for a numerical value,
   reproduce the value accurately.
6. Provide a clear, concise and structured answer.
7. Do not use your general knowledge to fill gaps in the context.

Retrieved Context:

{context}
        """
    ),

    (
        "human",
        """
Question:

{question}

Provide the final answer based on the retrieved context.
        """
    )

])



# ==========================================================
# 3. GENERATE ANSWER
# ==========================================================

def generate_answer(query: str):

    if not query or not query.strip():

        raise ValueError(
            "User query cannot be empty."
        )

    query = query.strip()

    # ------------------------------------------------------
    # STEP 1: ADVANCED RETRIEVAL
    # ------------------------------------------------------

    print("\nSTEP 1: Starting advanced RAG retrieval...")

    retrieved_documents = advanced_retrieve(query)

    if not retrieved_documents:

        return {
            "question": query,
            "answer": (
                "I do not have enough relevant information "
                "to answer this question."
            ),
            "sources": [],
            "retrieved_chunks": 0
        }

    print(
        f"\nRetrieved documents: {len(retrieved_documents)}"
    )

    # ------------------------------------------------------
    # STEP 2: FORMAT CONTEXT
    # ------------------------------------------------------

    print("\nSTEP 2: Preparing context for LLM...")

    context = format_context(
        retrieved_documents
    )

    print("\n========== CONTEXT send TO LLM ==========")
    print(context)

    print("\n========== CONTEXT DIAGNOSTICS ==========")
    print("Context characters:", len(context))
    print("Repeated phrase count:", context.count("The finance charge is not the same"))
    print("Number of retrieved documents:", len(retrieved_documents))

    # ------------------------------------------------------
    # STEP 3: CREATE PROMPT
    # ------------------------------------------------------

    print("\nSTEP 3: Creating prompt...")

    formatted_prompt = RAG_PROMPT.invoke({

        "context": context,

        "question": query

    })

    # ------------------------------------------------------
    # STEP 4: INSPECT EXACT LLM PROMPT
    # ------------------------------------------------------

    print("\n" + "=" * 80)
    print("EXACT PROMPT SENT TO LLM")
    print("=" * 80)

    for message in formatted_prompt.messages:

        print(f"\nROLE: {message.type}")

        print("\nCONTENT:")

        print(message.content)

    print("\n" + "=" * 80)
    print("END OF LLM PROMPT")
    print("=" * 80)

    # ------------------------------------------------------
    # STEP 5: CALL LLM
    # ------------------------------------------------------

    print("\nSTEP 4: Calling Ollama LLM...")

    response = llm.invoke(
        formatted_prompt
    )

    answer = response.content
    print("\n========== OLLAMA RESPONSE ==========")
    print("answer:", answer)

    print(
    "Repeated phrase count in response:",
    response.content.count("The finance charge is not the same")
    )

    # ------------------------------------------------------
    # STEP 6: COLLECT SOURCE METADATA
    # ------------------------------------------------------

    sources = []

    for document in retrieved_documents:

        sources.append({
            "source": document.metadata.get("source"),
            "section_title": document.metadata.get(
                "section_title"
            ),
            "section_number": document.metadata.get(
                "section_number"
            ),
            "page_start": document.metadata.get(
                "page_start"
            ),
            "page_end": document.metadata.get(
                "page_end"
            ),
            "rrf_score": document.metadata.get(
                "rrf_score"
            )
        })

    # ------------------------------------------------------
    # STEP 7: RETURN FINAL RESULT
    # ------------------------------------------------------

    result = {

        "question": query,

        "answer": answer,

        "sources": sources,

        "retrieved_chunks": len(retrieved_documents)

    }

    return result


# ==========================================================
# 4. MAIN
# ==========================================================

if __name__ == "__main__":

    query = (
        "What is the finance charge on an SBI credit card "
        "and when is it applied?"
    )

    result = generate_answer(query)

    print("\n" + "=" * 80)
    print("FINAL GENERATED ANSWER")
    print("=" * 80)

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nRETRIEVED CHUNKS:")
    print(result["retrieved_chunks"])

    print("\nSOURCES:")

    for source in result["sources"]:

        print(source)

    print("\n" + "=" * 80)
    print("ADVANCED RAG GENERATION COMPLETED")
    print("=" * 80)
