# Askly: LlamaIndex Ingestion and Retrieval Plan

## Goal and Current State

Askly is a context-aware HR policy assistant. This plan covers reading the policy files in `data/docs/`, chunking them, storing dense vectors in Pinecone, and retrieving evidence with a hybrid search and cross-encoder reranker.

This document records the design and current implementation status. The ingestion and retrieval modules are in `ingestion/pipeline.py` and `retreival/query_engine.py`; the Streamlit UI and FastAPI chat route are wired together through `POST /api/v1/chat`.

The data folder currently contains seven Markdown documents. The settings in `config.py` specify Ollama's `nomic-embed-text` model, a configured embedding dimension of 768, and the Pinecone index name `askly-index-ollama`. The embedding probe returned 768 dimensions, and the matching cosine Pinecone index has been created.

The Askly virtual environment has LlamaIndex Core `0.14.26` and the file reader integration `0.8.0`. I verified that this installed Core exports `VectorStoreIndex`, `SummaryIndex`, `KeywordTableIndex`, `QueryFusionRetriever`, and `SentenceTransformerRerank`. The Pinecone, Ollama-embedding, Ollama-LLM, and BM25 integrations are now declared in `requirements.txt` and installed in the Askly virtual environment.

The final ingestion pass indexed 755 content-bearing chunks from the seven Markdown files in Pinecone namespace `askly-policies-dev` and saved the BM25 index under the ignored `data/index_cache/` directory. Pinecone namespace IDs were reconciled against the manifest; no stale vectors remain.

## Technology Boundary

For this pipeline, LlamaIndex will own document loading, parsing, chunking, embedding integration, indexing, retrieval, fusion, and reranking. We will not use LangChain retrievers for this slice. LangChain can remain an option for a later generation/orchestration stage if you still want it there; it is not needed to implement the hybrid retriever described here.

The build is staged and each step has been exercised: preview chunks, validate embeddings/index settings, upsert into Pinecone, build BM25, then run hybrid retrieval, RRF, reranking, and answer synthesis. Re-indexing reconciles IDs only in the dedicated Askly namespace.

## Which LlamaIndex Indexes Fit Askly?

### `VectorStoreIndex`: use for the main policy index

This is the right primary index for semantic retrieval. Each chunk is embedded and stored in Pinecone with its text and source metadata. At question time, the vector retriever finds semantically similar chunks. It also provides the dense side of the hybrid search.

### `SummaryIndex`: available, optional later

`SummaryIndex` organizes nodes for summary-oriented querying. It is not a replacement for the Pinecone vector index or BM25, and it does not by itself provide the hybrid retrieval we need. We can evaluate it later for broad questions such as "summarize the leave policies," but it is not part of the first implementation because exact policy evidence and citations are the priority.

### `KeywordTableIndex`: available, not the BM25 component

`KeywordTableIndex` extracts keywords and maps them to nodes. That is different from BM25, which scores query terms against the indexed text. Since the explicit requirement is dense plus BM25 search, we will use LlamaIndex's `BM25Retriever` rather than introduce a second keyword mechanism. This keeps the first hybrid design easier to inspect and avoids confusing keyword extraction with lexical ranking.

### `TableIndex`: not a core index in the installed version

I checked the installed `llama_index.core` exports: there is no class named `TableIndex`. The current corpus is Markdown policy text, so Markdown tables should remain part of their surrounding policy section and be retrieved as text. If Askly later needs calculations or filters over CSV/SQL data, we should design a separate structured-data query path (for example, a LlamaIndex SQL or DataFrame query engine); that is a different problem from policy passage retrieval.

**MVP choice:** one `VectorStoreIndex` backed by Pinecone, plus a local LlamaIndex `BM25Retriever` over the same chunk nodes. `SummaryIndex` and `KeywordTableIndex` are not needed to produce the first hybrid results.

## Chunking Strategy

### 1. Read only the intended source documents

Use LlamaIndex's `SimpleDirectoryReader` on `data/docs/`, restricted to supported extensions such as `.md`. Each loaded `Document` should retain its filename and source path. Do not ingest `.env`, index files, or other generated artifacts.

### 2. Split on Markdown structure first

Use `MarkdownNodeParser` to recognize headings and create section-aware nodes. This gives policy headings useful boundaries and carries a `header_path` metadata value. A small runtime check with the installed version showed that the leaf heading may remain in the node text while `header_path` contains only its parent path, so we must inspect real output and derive a complete `section_path` without assuming the metadata is already the full citation.

### 3. Split by paragraph, then sentence-aware size

After `MarkdownNodeParser` identifies a section, split its text at blank-line paragraph boundaries. Each paragraph becomes its own node and inherits the section path and source-document relationship. If a paragraph starts with a simple label such as `Sick Leave:` or `Examples:`, append that label to the section path for a more precise citation.

Use LlamaIndex `SentenceSplitter(chunk_size=512, chunk_overlap=80)` only within an individual paragraph when it is too long. For paragraphs labeled `Examples`, use a smaller `SentenceSplitter(chunk_size=48, chunk_overlap=0)` so separate examples (such as planned surgery and a child's illness) do not share one retrieval chunk. This keeps complete paragraphs/rules together while avoiding unrelated neighboring examples.

The current preview contains 755 chunks across the seven Markdown files. Inspect leave-policy chunks and a longer non-HR document after every chunking change; adjust size/overlap only when evidence shows a rule is being split or unrelated material is still joined.

### 4. Attach citation and identity metadata

Every final chunk should keep metadata such as:

- `file_name` and a project-relative source path
- `section_path`, including the relevant Markdown heading(s)
- stable `document_id`, `chunk_index`, and `chunk_id`
- `last_updated` or policy version only when it is actually present in the source

Do not invent page numbers for Markdown files. A citation can use filename plus section heading and a short excerpt. Keep the original chunk text available for the BM25 retriever and for evidence display.

For safe re-indexing, IDs should be stable for the same source, section, and chunk position. The ingestion job should track which chunk IDs belong to each file so it can update changed chunks and remove stale chunks for that file without clearing the whole Pinecone index.

## Storage and Embeddings

Use `OllamaEmbedding` with the configured `nomic-embed-text` model to embed the chunks. Before any Pinecone write, embed a test string and confirm `len(embedding) == settings.ollama_embedding_dimensions`. The Pinecone index must use that exact dimension and a compatible metric (proposed: cosine similarity).

Use the configured Askly Pinecone index, not the separate job-description index. Adapt the LlamaIndex `PineconeVectorStore` to the Pinecone index, place it in a LlamaIndex `StorageContext`, and build the `VectorStoreIndex` from the prepared nodes. The source documents remain canonical; Pinecone stores the searchable vectors and metadata.

The lexical retriever also needs the chunk text, which should not be assumed to come back from Pinecone in a form suitable for rebuilding BM25. For the first small corpus, build BM25 from the same parsed chunk nodes and persist/reload those nodes locally under a generated cache directory such as `data/index_cache/`. Keep that cache out of source control. The indexing command should be separate from FastAPI chat startup so requests never re-ingest or re-index documents.

### Storage pseudocode (illustrative, not executable)

```text
documents = SimpleDirectoryReader(
	input_dir="data/docs",
	required_exts=[".md"],
).load_data()

section_nodes = MarkdownNodeParser().get_nodes_from_documents(documents)

for each section_node:
	section_path = derive_section_path(section_node)
	for paragraph in split_on_blank_lines(section_node.text):
		paragraph_path = add_leading_label(section_path, paragraph)
		if paragraph_path ends with "> Examples":
			chunks = SentenceSplitter(48, 0).split_text(paragraph)
		else:
			chunks = SentenceSplitter(512, 80).split_text(paragraph)
		for chunk in chunks:
			create_text_node(chunk, source_metadata, paragraph_path)

preview nodes and stop for review before Pinecone writes

embedding_model = OllamaEmbedding(
	model_name=settings.ollama_embedding_model,
	base_url=settings.ollama_base_url,
)
assert embedding_dimension(embedding_model) == settings.ollama_embedding_dimensions

pinecone_store = PineconeVectorStore(
	pinecone_index=connect_to_configured_askly_index(),
	namespace="askly-policies-dev",
)
storage_context = StorageContext.from_defaults(vector_store=pinecone_store)
vector_index = VectorStoreIndex(
	nodes,
	storage_context=storage_context,
	embed_model=embedding_model,
)

persist the source nodes needed to construct the local BM25 retriever
```

## Hybrid Retrieval with LlamaIndex

The dense and lexical retrievers answer different kinds of queries:

- **Dense retriever:** uses `VectorStoreIndex.as_retriever()` and Pinecone similarity. It can find paraphrases even when the question and policy use different wording.
- **BM25 retriever:** uses `BM25Retriever` over the same local chunk nodes. It is useful for exact terms, names, product labels, and phrases such as `PeopleHub`.
- **Fusion:** use LlamaIndex `QueryFusionRetriever` with `FUSION_MODES.RECIPROCAL_RANK`. It merges ranked lists by rank position rather than comparing raw scores, because cosine similarity and BM25 scores are on different scales.

For the first version, retrieve up to 20 candidates from each retriever and set `num_queries=1`. The installed Core implementation starts with the original query and only calls its query-generation LLM when `num_queries > 1`; this deliberately avoids alternate-query generation. Core still resolves an LLM when constructing `QueryFusionRetriever` if none is passed, so the implementation explicitly passes Askly's configured Ollama LLM rather than allowing resolution of LlamaIndex's default provider. Conversation-aware rewriting for follow-ups is a subsequent step: turn "And what about sick leave?" into a standalone retrieval query using prior turns, then send that query to both retrievers.

RRF combines each node's ranks using:

```text
rrf_score(node) = sum over retrievers [1 / (60 + zero_based_rank(node, retriever))]
where the first result has rank 0, matching LlamaIndex Core 0.14.26
```

If the same node appears in both result lists, LlamaIndex deduplicates it by node hash, adds its rank contributions, and returns it once. This rewards chunks found by both semantic and lexical search without treating their raw relevance scores as comparable.

### Hybrid retrieval pseudocode (illustrative, not executable)

```text
vector_retriever = vector_index.as_retriever(similarity_top_k=20)
bm25_retriever = BM25Retriever.from_defaults(
	nodes=local_chunk_nodes,
	similarity_top_k=20,
)

hybrid_retriever = QueryFusionRetriever(
	retrievers=[vector_retriever, bm25_retriever],
	llm=ollama_llm,
	mode=FUSION_MODES.RECIPROCAL_RANK,
	similarity_top_k=20,
	num_queries=1,
	use_async=False,
)

fused_nodes = hybrid_retriever.retrieve(standalone_query)
```

The installed Core confirms the `RECIPROCAL_RANK` mode and its value is `reciprocal_rerank`. The BM25 integration is installed and the retriever can persist and reload its index locally; its persisted-index round trip was tested using the HR handbook without Pinecone access.

## QueryEngine: From a Query to an Answer

`QueryFusionRetriever` and `QueryEngine` have different jobs:

- `QueryFusionRetriever` is the retrieval component. It calls dense and BM25 search, then returns their fused `NodeWithScore` results. It does not write an answer.
- `RetrieverQueryEngine` is the query-to-answer pipeline. It calls the retriever, passes the returned nodes through its configured node postprocessors, then gives the remaining evidence to a response synthesizer and LLM.
- The cross-encoder belongs in `node_postprocessors`. In this design the order is: hybrid retrieval and RRF, cross-encoder reranking, then answer synthesis.

At runtime, the user message and recent conversation history first produce a standalone retrieval query. The query engine receives that string. It does not remember earlier turns by itself; conversation history stays in the chat/API layer and is used to resolve follow-ups before calling the engine.

We will use LlamaIndex's `RetrieverQueryEngine.from_args(...)` to construct the engine with the hybrid retriever, the Ollama LLM, and the cross-encoder postprocessor. Calling `query_engine.query(standalone_query)` returns a LlamaIndex `Response`: `response.response` contains the synthesized answer and `response.source_nodes` contains the evidence nodes used by the synthesizer. The FastAPI layer will map those nodes to the existing `ChatResponse` citation fields; it will not ask the UI to interpret raw LlamaIndex objects.

The API's `ChatResponse` and a possible LLM structured-output model have separate purposes. `ChatResponse` is the external HTTP contract. If we later want the LLM to produce a structured answer draft, we can evaluate LlamaIndex's `output_cls` support and validate that draft before mapping it to `ChatResponse`.

For retrieval debugging, we can call `hybrid_retriever.retrieve(query)` directly to inspect fused results without generating an answer. The chat path should use `RetrieverQueryEngine` so retrieval, reranking, and synthesis run in the intended order.

## Cross-Encoder Reranking

RRF cheaply combines the two candidate lists, but it does not deeply compare every candidate with the full question. After fusion, use LlamaIndex's `SentenceTransformerRerank` node postprocessor with a cross-encoder model. The current model is `cross-encoder/ms-marco-MiniLM-L-6-v2`: score each `(standalone_query, candidate_chunk)` pair, sort by that score, and keep the best 3 chunks for answer synthesis. CPU execution is configured because the default Apple MPS placement exhausted available GPU memory in a local test.

The model is downloaded/loaded by Sentence Transformers, so first use may need access to Hugging Face. We should confirm model availability and local runtime constraints, then compare the top results on a small hand-reviewed set before treating that model choice as final. Reranking changes order; it must not discard source metadata.

### QueryEngine pseudocode (illustrative, not executable)

```text
reranker = SentenceTransformerRerank(
	model="cross-encoder/ms-marco-MiniLM-L-6-v2",
	top_n=3,
	device="cpu",
)
ollama_llm = Ollama(
	model=settings.ollama_llm_model,
	base_url=settings.ollama_base_url,
)

query_engine = RetrieverQueryEngine.from_args(
	retriever=hybrid_retriever,
	llm=ollama_llm,
	node_postprocessors=[reranker],
	response_mode="simple_summarize",
)

response = query_engine.query(standalone_query)
answer_text = response.response
citations = [
	SourceCitation(
		document=node.metadata["file_name"],
		section=node.metadata["section_path"],
		excerpt=node.text,
	)
	for node in response.source_nodes
]

chat_response = ChatResponse(
	conversation_id=conversation_id,
	status="answered" if citations else "insufficient_context",
	answer=answer_text,
	sources=citations,
)
```

## LlamaIndex Integrations

The current `requirements.txt` includes `llama-index-core`, `llama-index-readers-file`, `sentence-transformers`, and these integration packages:

- `llama-index-vector-stores-pinecone` for the LlamaIndex Pinecone adapter
- `llama-index-embeddings-ollama` for Ollama embeddings through LlamaIndex
- `llama-index-llms-ollama` for Ollama answer generation through the LlamaIndex QueryEngine
- `llama-index-retrievers-bm25` for `BM25Retriever`

All four integrations have been installed into the Askly virtual environment and their imports/signatures were checked. Package versions are not pinned yet; we can add constraints after confirming the initial pipeline works with the configured Ollama and Pinecone services.

## Indexing and Retrieval Checks

Before moving to answer generation, test both retrieval methods and inspect the actual text and citations:

- Semantic paraphrase: "I need time away for an operation" should find the medical-leave example.
- Exact lexical term: `PeopleHub` should find the sick-leave recording instructions.
- Distinct rule: ask about sick leave and ensure it retrieves the sick-leave section, not just PTO.
- Follow-up: ask about medical leave, then "And what about sick leave?" and confirm the resolved query retains the new topic and useful history.
- Unsupported detail: ask for a portal workflow or certificate requirement when the text does not support it; retrieval should not manufacture evidence.
- Citation: each final node should still expose its source filename and section after fusion and reranking.
- Re-ingestion: running the indexer twice should not create duplicate vectors or leave stale chunks for changed source files.

Chunk preview, embedding dimension validation, Pinecone indexing, BM25 persistence, and live Pinecone/Ollama query tests have been completed. Paragraph-first chunking isolates the surgery example and carries its `Examples` section metadata. QueryEngine uses one-pass synthesis and three CPU-reranked chunks. The Streamlit agent API test submitted medical-leave and sick-leave messages through the actual UI session; both received rendered responses and citations from FastAPI.

## Deferred and Later Work

- Add conversation-aware standalone-query rewriting before dense and BM25 retrieval; the API currently accepts history but queries with the latest message alone.
- Continue validating response grounding and citations against the policy text.
- Keep proactive suggestions grounded in document content and explicitly mark no-evidence responses.
- Add RAGAs later, after a stable, manually reviewed set of questions and expected source passages exists.

## Current Status

The full UI-to-backend path is working. Pinecone contains 755 current vectors, BM25 is persisted locally, and live medical-leave/sick-leave questions return answers and citations through Streamlit. Conversation-aware query rewriting, retrieval-quality tuning, and RAGAs remain later work.