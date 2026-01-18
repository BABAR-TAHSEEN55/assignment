from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.documents import Document

load_dotenv()

FILE_PATH = Path(__file__).parent / "pdfs" / "relations.pdf"

loader = PyPDFLoader(str(FILE_PATH))
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)


def detect_math(text: str) -> bool:
    math_symbols = ["∫", "Σ", "√", "^", "_", "Δ", "π", "∞", "=", "+", "-", "/", "*"]
    return any(sym in text for sym in math_symbols)


def detect_table(text: str) -> bool:
    lines = text.split("\n")
    for line in lines:
        if "|" in line or "  " in line:
            return True
    return False


documents = []

for doc in docs:
    splits = text_splitter.split_text(doc.page_content)
    for split in splits:
        chunk_type = (
            "math" if detect_math(split) else "table" if detect_table(split) else "text"
        )
        documents.append(
            Document(
                page_content=split,
                metadata={
                    "page": doc.metadata.get("page"),
                    "file_name": FILE_PATH.name,
                    "source": "pdf",
                    "type": chunk_type,
                },
            )
        )

# print for debugg
# for d in documents[:800]:
#     print(d.metadata)
#     print(d.page_content[:300])

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
)

vector_store = QdrantVectorStore.from_documents(
    documents=documents,
    url="http://localhost:6333",
    collection_name="lizen",
    embedding=embeddings,
)

print(" Indexing of Documents done...")
