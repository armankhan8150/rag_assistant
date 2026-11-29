"""
Generates 4 sample files (PDF, DOCX, TXT, CSV) on the topic of AI Engineering.
Run once: python create_sample_data.py
"""

import os
import pandas as pd

os.makedirs("data", exist_ok=True)


# ── 1. TXT file - AI Engineering Glossary ─────────────────────────────────────
print("Creating glossary.txt …")
glossary_content = """AI Engineering Glossary
========================

RAG (Retrieval-Augmented Generation)
RAG is a technique that combines a retrieval system with a generative language model. Instead of relying solely on the model's training data, RAG fetches relevant documents from an external knowledge base and uses them as context for the LLM's answer. This reduces hallucination and allows the model to work with private or up-to-date information.

Embedding
An embedding is a numerical vector representation of text. Similar texts produce similar vectors in embedding space, which allows us to measure semantic similarity using distance metrics like cosine similarity. Models like all-MiniLM-L6-v2 from sentence-transformers produce 384-dimensional embeddings.

Vector Database
A vector database is a specialised storage system designed to store, index, and search high-dimensional embedding vectors efficiently. Examples include ChromaDB, Pinecone, Weaviate, and FAISS. ChromaDB is open-source and supports persistent local storage.

Chunking
Chunking is the process of splitting long documents into smaller pieces (chunks) before embedding them. Chunk size is typically 500-1000 characters. Overlapping chunks (by 10-20%) help avoid losing context at chunk boundaries.

LLM (Large Language Model)
A large language model is a neural network trained on massive text corpora that can understand and generate human language. Examples include GPT-4 (OpenAI), LLaMA (Meta), Gemini (Google), and Mistral. LLMs are the generation component of a RAG pipeline.

System Prompt
A system prompt is a set of instructions given to the LLM before the user's question. In RAG systems, the system prompt instructs the model to answer only from the provided context, cite sources, and say "I don't know" when the answer is not found.

Hallucination
Hallucination refers to when an LLM generates confident-sounding but factually incorrect or fabricated information. RAG reduces hallucination by grounding the model's response in retrieved documents.

Fine-tuning
Fine-tuning is the process of continuing to train a pre-trained LLM on a smaller domain-specific dataset to adapt its behaviour. Unlike RAG, fine-tuning bakes knowledge into the model's weights, which cannot be updated at runtime.

Semantic Search
Semantic search retrieves documents based on meaning rather than keyword matching. It encodes the query as an embedding and finds documents with the most similar embeddings. This is more robust than BM25 or TF-IDF for understanding intent.

Cosine Similarity
Cosine similarity measures the angle between two vectors, returning a value from -1 to 1 (or 0 to 1 for non-negative embeddings). A cosine similarity of 1 means the vectors are identical in direction (most similar), while 0 means they are orthogonal (unrelated).

Agent
In AI, an agent is a system that uses an LLM to reason, plan, and take actions using tools (such as web search, code execution, or database queries). Agents can operate autonomously or with human-in-the-loop supervision.

LangChain
LangChain is a popular Python framework for building LLM-powered applications. It provides abstractions for chains, agents, memory, document loaders, and vector store integrations, making it easier to build RAG and agentic systems.

LangGraph
LangGraph is a framework built on top of LangChain for designing stateful, multi-step AI workflows as directed graphs. It is particularly useful for building multi-agent systems and complex decision flows with loops and conditional branching.

Token
A token is the basic unit of text processed by an LLM. Words are split into subword tokens. Most LLMs have a context window (e.g., 8192 tokens) that limits how much text can be processed in a single call. Pricing for LLM APIs is typically per million tokens.

Prompt Engineering
Prompt engineering is the practice of designing effective inputs to LLMs to elicit better, more accurate, or more consistent outputs. Techniques include chain-of-thought prompting, few-shot examples, role assignment, and output format specification.
"""

with open("data/glossary.txt", "w", encoding="utf-8") as f:
    f.write(glossary_content)
print("  ✅ data/glossary.txt created")


# ── 2. CSV file - LLM Model Comparison ────────────────────────────────────────
print("Creating llm_comparison.csv …")
llm_data = [
    {
        "Model": "GPT-4o",
        "Provider": "OpenAI",
        "Context Window": "128k tokens",
        "Cost (input)": "$5 per 1M tokens",
        "Cost (output)": "$15 per 1M tokens",
        "Strengths": "Multimodal, strong reasoning, function calling",
        "Best Use Case": "Complex reasoning, vision tasks, enterprise apps",
        "Open Source": "No",
        "API Available": "Yes",
    },
    {
        "Model": "Claude 3.5 Sonnet",
        "Provider": "Anthropic",
        "Context Window": "200k tokens",
        "Cost (input)": "$3 per 1M tokens",
        "Cost (output)": "$15 per 1M tokens",
        "Strengths": "Long context, coding, safety, instruction following",
        "Best Use Case": "Long document analysis, coding assistants, agentic tasks",
        "Open Source": "No",
        "API Available": "Yes",
    },
    {
        "Model": "LLaMA 3.1 70B",
        "Provider": "Meta",
        "Context Window": "128k tokens",
        "Cost (input)": "Free (self-hosted) / $0.59 via Groq",
        "Cost (output)": "Free (self-hosted) / $0.79 via Groq",
        "Strengths": "Open source, strong performance, fine-tunable",
        "Best Use Case": "Self-hosted deployments, fine-tuning, research",
        "Open Source": "Yes",
        "API Available": "Yes (via Groq, Together AI, Fireworks)",
    },
    {
        "Model": "Gemini 1.5 Flash",
        "Provider": "Google",
        "Context Window": "1M tokens",
        "Cost (input)": "$0.075 per 1M tokens",
        "Cost (output)": "$0.30 per 1M tokens",
        "Strengths": "Very large context window, fast, multimodal, cheap",
        "Best Use Case": "Long document Q&A, RAG with large corpora, real-time apps",
        "Open Source": "No",
        "API Available": "Yes",
    },
    {
        "Model": "Mistral 7B",
        "Provider": "Mistral AI",
        "Context Window": "32k tokens",
        "Cost (input)": "Free (self-hosted)",
        "Cost (output)": "Free (self-hosted)",
        "Strengths": "Lightweight, fast, open source, low resource requirements",
        "Best Use Case": "Edge deployment, low-latency apps, fine-tuning experiments",
        "Open Source": "Yes",
        "API Available": "Yes (via Mistral API, Ollama)",
    },
    {
        "Model": "LLaMA 3.1 8B (Groq)",
        "Provider": "Meta / Groq",
        "Context Window": "128k tokens",
        "Cost (input)": "$0.05 per 1M tokens",
        "Cost (output)": "$0.08 per 1M tokens",
        "Strengths": "Very fast inference via Groq, free tier available",
        "Best Use Case": "Prototyping, chatbots, RAG pipelines needing low latency",
        "Open Source": "Yes",
        "API Available": "Yes (via Groq free tier)",
    },
    {
        "Model": "Qwen2.5 72B",
        "Provider": "Alibaba",
        "Context Window": "128k tokens",
        "Cost (input)": "Free (self-hosted)",
        "Cost (output)": "Free (self-hosted)",
        "Strengths": "Strong multilingual, math and coding abilities, fully open",
        "Best Use Case": "Multilingual apps, code generation, math reasoning",
        "Open Source": "Yes",
        "API Available": "Yes (via Together AI)",
    },
]

df = pd.DataFrame(llm_data)
df.to_csv("data/llm_comparison.csv", index=False)
print("  ✅ data/llm_comparison.csv created")


# ── 3. DOCX file - AI Project Coding Standards ────────────────────────────────
print("Creating coding_standards.docx …")
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

doc = Document()

# Title
title = doc.add_heading("AI Engineering Coding Standards", level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER

doc.add_paragraph(
    "These standards apply to all Python projects involving LLMs, RAG systems, "
    "agents, and machine learning. Following these guidelines ensures that code is "
    "maintainable, reproducible, and production-ready."
)

doc.add_heading("1. Project Structure", level=1)
doc.add_paragraph(
    "Every AI project must follow a standard directory layout. Place all source code "
    "in a named package (e.g., rag/, agents/, models/). Keep configuration in a "
    "config.py or config.yaml file. Store data in a data/ directory. Use a notebooks/ "
    "directory for Jupyter experiments and an tests/ directory for unit and integration tests."
)

doc.add_heading("2. Environment & Secrets", level=1)
doc.add_paragraph(
    "Never hardcode API keys, passwords, or secrets in your code. Store all secrets in "
    "a .env file and load them with python-dotenv. Add .env to .gitignore immediately. "
    "For deployment, use the platform's native secrets manager (Streamlit Secrets, "
    "HuggingFace Spaces Secrets, AWS Secrets Manager, etc.)."
)

doc.add_heading("3. Dependency Management", level=1)
doc.add_paragraph(
    "Pin all dependencies in requirements.txt with version constraints. Use virtual "
    "environments (venv or conda). Separate production requirements from development "
    "requirements. Document the minimum Python version. Include a setup.py or pyproject.toml "
    "for installable packages."
)

doc.add_heading("4. Code Style", level=1)
doc.add_paragraph(
    "Follow PEP 8. Use type hints on all function signatures. Write docstrings for all "
    "public functions and classes. Maximum line length is 100 characters. Use f-strings "
    "for string formatting. Run ruff or flake8 for linting and black for formatting "
    "before committing code."
)

doc.add_heading("5. LLM API Best Practices", level=1)
doc.add_paragraph(
    "Always wrap LLM API calls in try-except blocks to handle rate limits, authentication "
    "errors, and network failures. Implement exponential backoff for retries. Never log "
    "API keys. Use streaming responses for long generations to improve user experience. "
    "Track token usage and cost for every production call."
)

doc.add_heading("6. RAG Pipeline Standards", level=1)
doc.add_paragraph(
    "Chunk documents at 500-1000 characters with 10-20% overlap. Use all-MiniLM-L6-v2 "
    "for embedding unless a domain-specific model is required. Use cosine similarity for "
    "retrieval. Set a similarity threshold (e.g., 0.30) below which no context is returned. "
    "Always include source file name and location in chunk metadata. Deduplicate chunks "
    "before ingesting to prevent redundant storage."
)

doc.add_heading("7. Evaluation", level=1)
doc.add_paragraph(
    "Every RAG or LLM application must have an evaluation strategy. Use RAGAS or a custom "
    "test set to measure faithfulness (does the answer come from the context?), answer "
    "correctness (is it right?), and context recall (did retrieval find the right chunks?). "
    "Log evaluation results alongside the model version and prompt version."
)

doc.add_heading("8. Testing", level=1)
doc.add_paragraph(
    "Write unit tests for loaders, chunkers, and prompt builders. Write integration tests "
    "that mock LLM API responses. Use pytest as the testing framework. Aim for at least 70% "
    "code coverage on the core pipeline. Run tests in CI/CD before merging any pull request."
)

doc.add_heading("9. Documentation", level=1)
doc.add_paragraph(
    "Every project must have a README.md that includes: project description, architecture "
    "diagram, setup instructions, environment variable list, usage examples, and deployment "
    "instructions. Add inline comments to explain non-obvious decisions, especially in prompt "
    "engineering code."
)

doc.add_heading("10. Version Control", level=1)
doc.add_paragraph(
    "Use Git with meaningful commit messages (feat:, fix:, docs:, refactor: prefixes). "
    "Never commit .env files, model checkpoints, or large data files. Use .gitignore. "
    "Branch from main for each feature or fix. Squash commits before merging to main. "
    "Tag releases with semantic versioning (v1.0.0, v1.1.0, etc.)."
)

doc.save("data/coding_standards.docx")
print("  ✅ data/coding_standards.docx created")


# ── 4. PDF file - RAG System Architecture Guide ───────────────────────────────
print("Creating rag_guide.pdf …")
from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.cell(0, 10, "RAG System Architecture Guide", align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 10)
        self.cell(0, 8, "AI Engineering Knowledge Base - Internal Reference", align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def chapter_title(self, title):
        self.set_font("Helvetica", "B", 13)
        self.set_fill_color(230, 240, 255)
        self.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT", fill=True)
        self.ln(2)

    def body_text(self, text):
        self.set_font("Helvetica", "", 11)
        self.multi_cell(0, 7, text)
        self.ln(4)

pdf = PDF()
pdf.add_page()

pdf.chapter_title("1. What is RAG?")
pdf.body_text(
    "Retrieval-Augmented Generation (RAG) is an AI architecture that improves the quality "
    "and reliability of LLM outputs by retrieving relevant information from an external "
    "knowledge base before generating a response.\n\n"
    "Unlike a standard LLM that relies only on its training data, a RAG system can answer "
    "questions about private documents, real-time data, and domain-specific knowledge without "
    "requiring expensive fine-tuning. The key insight is: show the model the relevant text, "
    "then ask it to answer from that text."
)

pdf.chapter_title("2. Core RAG Pipeline")
pdf.body_text(
    "An offline indexing phase and an online query phase make up every RAG system.\n\n"
    "OFFLINE PHASE (run once or on update):\n"
    "  Step 1: Document Loading - Parse PDFs, DOCX, TXT, CSV files into plain text\n"
    "  Step 2: Chunking - Split long texts into 500-1000 character chunks with overlap\n"
    "  Step 3: Embedding - Convert each chunk into a vector using an embedding model\n"
    "  Step 4: Indexing - Store chunks + embeddings + metadata in a vector database\n\n"
    "ONLINE PHASE (runs for each user query):\n"
    "  Step 5: Query Embedding - Encode the user's question as a vector\n"
    "  Step 6: Retrieval - Find the top-k most similar chunks from the vector DB\n"
    "  Step 7: Augmentation - Inject retrieved chunks into the LLM system prompt\n"
    "  Step 8: Generation - LLM generates an answer grounded in the retrieved context"
)

pdf.chapter_title("3. Choosing an Embedding Model")
pdf.body_text(
    "The embedding model converts text to vectors. The right choice depends on your use case.\n\n"
    "all-MiniLM-L6-v2 (sentence-transformers): 384 dimensions, 80MB, fast CPU inference. "
    "Best for general English text. Free and open source. Recommended for most RAG projects.\n\n"
    "text-embedding-ada-002 (OpenAI): 1536 dimensions, API-based. Higher quality but costs "
    "money and requires internet access. Good for production apps with OpenAI infrastructure.\n\n"
    "BAAI/bge-large-en-v1.5: 1024 dimensions, higher quality than MiniLM. Good choice if "
    "MiniLM quality is insufficient. Requires more memory.\n\n"
    "Rule of thumb: Start with all-MiniLM-L6-v2. Only switch if retrieval quality is poor."
)

pdf.chapter_title("4. Vector Databases Comparison")
pdf.body_text(
    "ChromaDB: Open source, easy to use, local or server mode, persistent storage. "
    "Best for: prototyping, small to medium projects, educational assignments.\n\n"
    "Pinecone: Managed cloud service, highly scalable, fast. "
    "Best for: production apps needing millions of vectors, no self-hosting.\n\n"
    "FAISS (Facebook AI): In-memory, extremely fast, no persistence by default. "
    "Best for: batch search, offline processing, maximum performance.\n\n"
    "Weaviate: Open source, GraphQL API, hybrid search. "
    "Best for: projects needing keyword + semantic search hybrid.\n\n"
    "Qdrant: Open source, written in Rust, fast and scalable. "
    "Best for: high-performance production deployments."
)

pdf.chapter_title("5. RAG Failure Modes and Fixes")
pdf.body_text(
    "HALLUCINATION: LLM generates answers not in the context.\n"
    "Fix: Use a strict system prompt that forbids using outside knowledge. "
    "Set temperature to 0.1-0.3.\n\n"
    "POOR RETRIEVAL: The right chunks are not retrieved.\n"
    "Fix: Improve chunking strategy, reduce chunk size, increase overlap, "
    "try hybrid search (keyword + semantic).\n\n"
    "CONTEXT OVERFLOW: Too many chunks overflow the LLM context window.\n"
    "Fix: Limit to top-3 to top-5 chunks. Use a reranker to select the best ones.\n\n"
    "MISSING KNOWLEDGE: Relevant information is not in the knowledge base.\n"
    "Fix: Ingest more comprehensive documents. Use web search as a fallback tool.\n\n"
    "DUPLICATE CONTENT: Same document ingested multiple times creates redundant chunks.\n"
    "Fix: Deduplicate using content hash as the vector DB ID. Use upsert instead of add."
)

pdf.chapter_title("6. Evaluation Metrics for RAG")
pdf.body_text(
    "Faithfulness: Does the answer come only from the retrieved context? "
    "Measured by checking if every claim in the answer is supported by the context.\n\n"
    "Answer Correctness: Is the generated answer factually correct compared to ground truth? "
    "Requires a golden answer for each test question.\n\n"
    "Context Recall: Did the retrieval step find all the relevant chunks needed to answer the "
    "question? Measured by checking if the ground truth is covered by retrieved chunks.\n\n"
    "Context Precision: Are the retrieved chunks actually relevant to the question? "
    "Measured as the proportion of relevant chunks in the top-k results.\n\n"
    "RAGAS (RAG Assessment) is a popular open-source framework that automates all four "
    "metrics using an LLM as the judge."
)

pdf.chapter_title("7. Production Deployment Checklist")
pdf.body_text(
    "Before deploying a RAG system to production, verify:\n"
    "  - API keys stored in secrets manager, never in code\n"
    "  - Input validation and banned content filtering\n"
    "  - Rate limiting on the LLM API calls\n"
    "  - Error handling for API failures, timeouts, and empty retrievals\n"
    "  - Logging of questions, retrieved chunks, and answers for monitoring\n"
    "  - Evaluation suite with at least 50 test questions\n"
    "  - Response latency under 5 seconds for 95th percentile\n"
    "  - Cost tracking per query\n"
    "  - Clear disclaimer that answers come from documents, not the model\n"
    "  - Regular re-indexing strategy when documents are updated"
)

pdf.output("data/rag_guide.pdf")
print("  ✅ data/rag_guide.pdf created")

print("\n🎉 All 4 sample files created in data/")
print("  📄 data/glossary.txt       (TXT)")
print("  📊 data/llm_comparison.csv (CSV)")
print("  📝 data/coding_standards.docx (DOCX)")
print("  📕 data/rag_guide.pdf      (PDF)")
