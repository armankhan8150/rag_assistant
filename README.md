# RAG Assistant

RAG Assistant is a document-grounded question-answering application built with Streamlit. It allows users to upload PDF, DOCX, TXT, Markdown, and CSV files, stores their content in a persistent ChromaDB vector database, and uses Groq-hosted language models to generate answers from relevant document context.

The application is designed to minimize unsupported responses by retrieving source chunks first and instructing the language model to answer only from the provided context.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ai-healthcare--bot.streamlit.app/)

---

## Application Screenshot

![RAG Assistant application interface](data/screenshot.png)

---

## Features

- Upload multiple PDF, DOCX, TXT, Markdown, or CSV documents
- Load and split documents into overlapping text chunks
- Generate semantic embeddings with `all-MiniLM-L6-v2`
- Persist document embeddings and metadata in ChromaDB
- Retrieve the most relevant context using cosine similarity
- Generate grounded answers with `openai/gpt-oss-20b` through Groq
- Display source files, locations, and similarity scores for retrieved chunks
- Filter questions and generated answers using a configurable banned-word list
- Maintain an in-session chat history
- Summarize the knowledge base by file and chunk count
- Clear chat history or the complete knowledge base

## Supported File Types

| File type | Extensions | Loader behavior |
|---|---|---|
| PDF | `.pdf` | Extracts text page by page |
| Microsoft Word | `.docx` | Loads non-empty paragraphs |
| Text | `.txt`, `.md` | Loads the complete document |
| CSV | `.csv` | Converts each row into column-and-value text |

## How It Works

```text
Uploaded documents
        |
        v
Format-specific document loaders
        |
        v
800-character chunks with 150-character overlap
        |
        v
384-dimensional sentence embeddings
        |
        v
Persistent ChromaDB knowledge base
        |
        v
Question embedding + cosine-similarity retrieval
        |
        v
Top 3 relevant chunks above the 0.30 threshold
        |
        v
Groq LLM grounded by source context
        |
        v
Citation-aware answer in the Streamlit chat
```

### Indexing

1. A document is parsed by the loader associated with its file extension.
2. The text is split into chunks of up to 800 characters with 150 characters of overlap.
3. Each chunk inherits its source filename, location, file type, and chunk index.
4. The `all-MiniLM-L6-v2` embedding model converts text into vectors.
5. ChromaDB stores the vectors, text, and metadata persistently in `chroma_db/`.

Chunk IDs are derived from an MD5 hash of the source filename and chunk text. Re-uploading identical content does not create duplicate entries.

### Retrieval and Generation

The application embeds the user's question and compares it with stored embeddings using cosine distance. It requests three candidate chunks and returns only results with a similarity score of at least 0.30.

The Groq model receives the retrieved chunks and a system prompt that requires:

- Answers to be based only on retrieved context
- Source filenames to be cited
- Concise answers of approximately three to five sentences
- An explicit "I don't know" response when the context is insufficient
- No fabricated or assumed information

The answer and question are both checked against `banned_words.txt`.

## Technology Stack

| Component | Technology |
|---|---|
| User interface | Streamlit |
| Vector database | ChromaDB |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding dimensions | 384 |
| Language model | `openai/gpt-oss-20b` through Groq |
| Language model temperature | `0.2` |
| Document loaders | PyPDF, python-docx, pandas |
| Environment configuration | python-dotenv |

## Project Structure

```text
rag_assistant/
├── app.py                  # Streamlit application and session state
├── rag/
│   ├── __init__.py         # Marks rag as a Python package
│   ├── loaders.py          # PDF, DOCX, TXT/MD, and CSV loaders
│   ├── chunker.py          # Text splitting and metadata preservation
│   ├── vectorstore.py       # Embeddings, ChromaDB, retrieval, and deduplication
│   └── llm.py              # Groq client, system prompt, and context formatting
├── data/
│   ├── screenshot.png      # Application interface screenshot
│   ├── rag_guide.pdf       # Sample RAG reference document
│   ├── coding_standards.docx
│   ├── llm_comparison.csv
│   └── glossary.txt
├── create_sample_data.py   # Generates the sample data files
├── banned_words.txt        # Restricted terms for question and answer filtering
├── chroma_db/              # Persistent vector database
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore
└── README.md
```

## Installation

### Prerequisites

- Python 3.10 or newer
- A Groq API key

### 1. Clone the repository

```bash
git clone https://github.com/armankhan8150/rag_assistant.git
cd rag_assistant
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
venv\Scripts\activate.bat
```

macOS or Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Copy `.env.example` to `.env`, then replace the placeholder value:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
```

Create an API key at [Groq Console](https://console.groq.com). Do not commit `.env` or share the key publicly.

### 5. Generate sample documents

The sample files are already included in `data/`. To recreate them, run:

```bash
python create_sample_data.py
```

## Running the Application

Start Streamlit from the repository root:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, commonly `http://localhost:8501`.

## Usage

1. Start the application and confirm that the Groq API key is loaded.
2. Upload one or more supported documents from the sidebar.
3. Select **Ingest** to load, chunk, embed, and store the files.
4. Review the knowledge-base table to confirm that files and chunks were ingested.
5. Ask a question in the chat input.
6. Review the answer and expand the retrieved chunks to inspect their source, location, text, and similarity.

Use **Clear chat history** to reset the conversation or **Clear KB** to remove all entries from the ChromaDB knowledge base.

## Configuration

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | API key used to authenticate Groq requests |

### Retrieval and Chunking

The main defaults are defined in the application and RAG modules:

| Setting | Default |
|---|---|
| Chunk size | 800 characters |
| Chunk overlap | 150 characters |
| Embedding model | `all-MiniLM-L6-v2` |
| Candidate chunks | 3 |
| Minimum similarity | 0.30 |
| LLM temperature | 0.2 |
| Maximum generated tokens | 512 |

### Banned Words

Edit `banned_words.txt` to change the restricted terms. Add one term per line. Matching is case-insensitive and applies to both questions and generated answers.

## Streamlit Cloud Deployment

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io).
3. Create a new app and select `app.py` as the main file.
4. Add the Groq API key under **App settings > Secrets**:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

5. Deploy the application.

Do not store API keys in source files or in the public repository.

## Troubleshooting

### Groq API key not found

Verify that `.env` exists in the repository root and contains `GROQ_API_KEY`. For Streamlit Cloud, confirm that the key is present in app secrets.

### No documents ingested

Upload at least one supported file and select **Ingest**. Check the ingest log for loader or file-format errors.

### The assistant cannot answer a question

The retrieved chunks may not pass the 0.30 similarity threshold. Rephrase the question or ingest more relevant source material.

### ChromaDB state appears stale

The vector database is persistent in `chroma_db/`. Use **Clear KB** to remove the collection, or delete the `chroma_db/` directory when the application is stopped.
