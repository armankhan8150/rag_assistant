""""
Note: __init__.py is intentionally left empty.

Yes, that's intentional. __init__.py just tells Python that the rag/ folder is a package so you can import from it like this:

python
from rag.loaders import load_file
from rag.chunker import chunk_documents

Without it, Python wouldn't recognize rag/ as a module and those imports in app.py would fail.


"""