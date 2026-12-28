
import json
import os
from pathlib import Path

from datasets import Dataset
from langchain_ollama import ChatOllama

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    Faithfulness,
    FactualCorrectness
)

from app.rag_basic_retreival import retrieve_chunks


# --------------------------------------------------
# STEP 1: Project configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

GOLDEN_DATASET_PATH = (
    BASE_DIR / "data" / "evaluation" / "golden_dataset.json"
)

EVALUATION_OUTPUT_DIR = BASE_DIR / "data" / "evaluation" / "ragas_results"

EVALUATION_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

# Model that generates answers for your RAG application
GENERATION_MODEL = os.getenv(
    "RAG_GENERATION_MODEL",
    "qwen2.5:1.5b"
)

# Separate model that evaluates the generated answers
EVALUATOR_MODEL = os.getenv(
    "RAG_EVALUATOR_MODEL",
    "qwen2.5:1.5b"
)


# --------------------------------------------------
# STEP 2: Initialize generation LLM
# --------------------------------------------------

print("\nInitializing generation LLM...")

generation_llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

print("Generation LLM initialized.")


# --------------------------------------------------
# STEP 3: Initialize RAGAS evaluator LLM
# --------------------------------------------------

print("\nInitializing RAGAS evaluator LLM...")

evaluator_chat_model = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0
)

evaluator_llm = LangchainLLMWrapper(
    evaluator_chat_model
)

print("RAGAS evaluator initialized.")


# --------------------------------------------------
# STEP 4: Create generation prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are an assistant answering questions about
SBI credit card policies.

Use only the information available in the context.

Do not invent interest rates, fees, dates or policy rules.

If the context does not contain the requested information,
clearly state that the document does not provide it.

Distinguish between general policy information and
card-variant-specific information.

Provide a clear and concise answer.
"""


def generate_answer(query: str, documents: list) -> str:

    if not documents:
        return (
            "The supplied document does not contain "
            "enough information to answer this question."
        )

    # Combine the retrieved child chunks.
    context = "\n\n".join(
        document.page_content
        for document in documents
    )

    # Construct the prompt.
    full_prompt = f"""
{SYSTEM_PROMPT}

CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:
"""

    # Send the prompt to the generation LLM.
    response = generation_llm.invoke(full_prompt)

    return response.content


# --------------------------------------------------
# STEP 5: Load golden dataset
# --------------------------------------------------

def load_golden_dataset():

    with open(
        GOLDEN_DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        golden_data = json.load(file)

    print(
        f"\nLoaded {len(golden_data)} golden questions."
    )

    return golden_data


# --------------------------------------------------
# STEP 6: Execute RAG for every golden question
# --------------------------------------------------

def run_rag_tests(golden_data):

    evaluation_records = []

    for test_case in golden_data:

        question_id = test_case["id"]
        query = test_case["question"]
        reference = test_case["ground_truth"]

        print("\n" + "=" * 70)
        print(f"Running test: {question_id}")
        print(f"Question: {query}")
        print("=" * 70)

        # 1. Retrieve relevant child chunks from Pinecone.
        documents = retrieve_chunks(query)

        # 2. Generate answer using retrieved chunks.
        answer = generate_answer(query, documents)

        # 3. Extract actual retrieved contexts.
        contexts = [
            document.page_content
            for document in documents
        ]

        # 4. Extract source metadata for debugging.
        source_metadata = [
            document.metadata
            for document in documents
        ]

        print("\nGENERATED ANSWER:")
        print(answer)

        print("\nRETRIEVED CHUNK COUNT:")
        print(len(documents))

        # 5. Create RAGAS evaluation record.
        evaluation_records.append({

            "user_input": query,

            "retrieved_contexts": contexts,

            "response": answer,

            "reference": reference

        })

        # Save debugging details for each test.
        debug_record = {
            "id": question_id,
            "question": query,
            "expected_section": test_case["expected_section"],
            "reference": reference,
            "generated_answer": answer,
            "retrieved_contexts": contexts,
            "source_metadata": source_metadata
        }

        debug_path = (
            EVALUATION_OUTPUT_DIR /
            f"{question_id}_details.json"
        )

        with open(
            debug_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                debug_record,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

    return evaluation_records


# --------------------------------------------------
# STEP 7: Run RAGAS evaluation
# --------------------------------------------------

def evaluate_rag(evaluation_records):

    print("\nPreparing RAGAS evaluation dataset...")

    dataset = EvaluationDataset.from_list(
        evaluation_records
    )

    print("\nStarting RAGAS evaluation...")

    metrics = [

        # Checks whether relevant chunks are ranked higher.
        LLMContextPrecisionWithReference(),

        # Checks whether retrieved chunks cover the reference answer.
        LLMContextRecall(),

        # Checks whether generated claims are supported by context.
        Faithfulness(),

        # Checks generated answer against the reference answer.
        FactualCorrectness()

    ]

    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        raise_exceptions=True
    )

    print("\nRAGAS EVALUATION COMPLETED!")

    return results


# --------------------------------------------------
# STEP 8: Export evaluation results
# --------------------------------------------------

def save_results(results):

    scores_df = results.to_pandas()

    csv_path = (
        EVALUATION_OUTPUT_DIR /
        "ragas_scores.csv"
    )

    scores_df.to_csv(
        csv_path,
        index=False
    )

    print("\nINDIVIDUAL EVALUATION SCORES:")
    print(scores_df.to_string(index=False))

    summary = scores_df.mean(numeric_only=True)

    summary_path = (
        EVALUATION_OUTPUT_DIR /
        "ragas_summary.csv"
    )

    summary.to_frame(
        name="average_score"
    ).to_csv(summary_path)

    print("\nAVERAGE METRIC SCORES:")

    print(summary.to_string())

    print(f"\nDetailed scores saved to: {csv_path}")
    print(f"Summary saved to: {summary_path}")


# --------------------------------------------------
# STEP 9: Main execution
# --------------------------------------------------

def main():

    print("\n" + "#" * 70)
    print("STARTING SBI CREDIT CARD RAG EVALUATION")
    print("#" * 70)

    golden_data = load_golden_dataset()

    # Execute your actual RAG pipeline.
    evaluation_records = run_rag_tests(
        golden_data
    )

    # Evaluate retrieval and generation quality.
    results = evaluate_rag(
        evaluation_records
    )

    # Export scores.
    save_results(results)

    print("\nRAG EVALUATION FINISHED SUCCESSFULLY.")


if __name__ == "__main__":
    main()