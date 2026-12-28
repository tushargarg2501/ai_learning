from pinecone import Pinecone, ServerlessSpec

from app.config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_CLOUD,
    PINECONE_REGION,
    VECTOR_SIZE
)


# Connect to Pinecone
pc = Pinecone(
    api_key=PINECONE_API_KEY
)


def create_index():

    # Get existing indexes
    existing_indexes = pc.list_indexes().names()

    # Create index only if it doesn't exist
    if PINECONE_INDEX_NAME not in existing_indexes:

        print("Creating Pinecone index...")

        pc.create_index(
            name=PINECONE_INDEX_NAME,

            dimension=VECTOR_SIZE,

            metric="cosine",

            spec=ServerlessSpec(
                cloud=PINECONE_CLOUD,
                region=PINECONE_REGION
            )
        )

    # Wait until index is ready
    description = pc.describe_index(
        PINECONE_INDEX_NAME
    )

    import time

    while not description.status["ready"]:

        time.sleep(2)

        description = pc.describe_index(
            PINECONE_INDEX_NAME
        )

    print("Pinecone index is ready!")

    # Connect to the index
    return pc.Index(PINECONE_INDEX_NAME)