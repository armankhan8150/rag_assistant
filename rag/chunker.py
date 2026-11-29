"""
Text chunker: splits long documents into overlapping chunks of ~500-1000 characters.
Preserves source metadata on every chunk.
"""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """
    Split text into chunks of ~chunk_size characters with overlap.
    Tries to split on sentence/newline boundaries to keep chunks readable.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # Try to break at a natural boundary (newline or period)
        split_at = end
        for boundary in ["\n\n", "\n", ". ", "! ", "? ", " "]:
            pos = text.rfind(boundary, start + overlap, end)
            if pos != -1:
                split_at = pos + len(boundary)
                break

        chunk = text[start:split_at].strip()
        if chunk:
            chunks.append(chunk)

        start = split_at - overlap  # slide back by overlap

    return [c for c in chunks if c]


def chunk_documents(docs: list[dict], chunk_size: int = 800, overlap: int = 150) -> list[dict]:
    """
    Chunk a list of document dicts. Each chunk inherits the source metadata.
    Returns list of dicts: {text, source, location, file_type, chunk_index}
    """
    all_chunks = []
    for doc in docs:
        text_chunks = chunk_text(doc["text"], chunk_size=chunk_size, overlap=overlap)
        for i, chunk_text_str in enumerate(text_chunks):
            all_chunks.append({
                "text": chunk_text_str,
                "source": doc["source"],
                "location": doc["location"],
                "file_type": doc["file_type"],
                "chunk_index": i,
            })
    return all_chunks
