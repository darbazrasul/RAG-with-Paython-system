import os
from pathlib import Path

from dotenv import load_dotenv
from requests.exceptions import HTTPError

from llama_index.core import (
    VectorStoreIndex,
    Settings,
    load_index_from_storage,
)
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.prompts import PromptTemplate
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.readers.file import CSVReader, PDFReader
from pinecone import Pinecone, ServerlessSpec
from llama_index.vector_stores.pinecone import PineconeVectorStore

# ---------- NEW: load .env from project root ----------

# BASE_DIR = project root (where .env is located)
BASE_DIR = Path(__file__).resolve().parent.parent

# Load variables from C:\Users\VeeStore\chatBot\.env
load_dotenv(BASE_DIR / ".env")

# ---------- existing config ----------

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    print("⚠️  GOOGLE_API_KEY is not set. Set it before running.")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
if not PINECONE_API_KEY:
    print("⚠️  PINECONE_API_KEY is not set. Set it before running.")

SCRIPT_DIR = Path(__file__).resolve().parent

# Data folder next to chatbot.py → chat/data
DATA_DIR = SCRIPT_DIR / "data"
PERSIST_DIR = SCRIPT_DIR / "embeddings" / "index_storage"

PINECONE_INDEX_NAME = "custom-knowledge-base"  # you can rename

# ==========================
# Data loading
# ==========================

def load_csv_files(data_dir: str):
    """Load CSV files using LlamaIndex's CSVReader."""
    documents = []
    csv_files = list(Path(data_dir).glob("*.csv"))

    if not csv_files:
        print(f"⚠️  No CSV files found in {data_dir}")
        return documents

    print(f"📊 Found {len(csv_files)} CSV file(s)")

    reader = CSVReader()

    for csv_file in csv_files:
        try:
            print(f"   Loading: {csv_file.name}")
            docs = reader.load_data(file=csv_file)

            for doc in docs:
                doc.metadata["filename"] = csv_file.name
                doc.metadata["file_type"] = "csv"

            documents.extend(docs)
            print(f"   ✅ Loaded {len(docs)} document chunks from {csv_file.name}")
        except Exception as e:
            print(f"   ❌ Error loading {csv_file.name}: {e}")

    return documents


def load_pdf_files(data_dir: str):
    """Load PDF files using LlamaIndex's PDFReader."""
    documents = []
    pdf_files = list(Path(data_dir).glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  No PDF files found in {data_dir}")
        return documents

    print(f"📄 Found {len(pdf_files)} PDF file(s)")

    try:
        pdf_reader = PDFReader()

        for pdf_file in pdf_files:
            try:
                print(f"   Loading: {pdf_file.name}")
                docs = pdf_reader.load_data(file=pdf_file)
                for doc in docs:
                    doc.metadata["filename"] = pdf_file.name
                    doc.metadata["file_type"] = "pdf"
                documents.extend(docs)
                print(f"   ✅ Loaded {len(docs)} pages/chunks from {pdf_file.name}")
            except Exception as e:
                print(f"   ❌ Error loading {pdf_file.name}: {e}")
    except ImportError:
        print("   ⚠️ PDFReader not available. Install with: pip install llama-index-readers-file pypdf")

    return documents


def load_all_documents(data_dir: str):
    """Load all documents (CSV and PDF) from the data directory."""
    print(f"📚 Loading documents from: {data_dir}\n")

    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"❌ Directory '{data_dir}' does not exist! Creating directory...")
        data_path.mkdir(parents=True, exist_ok=True)
        return None

    csv_docs = load_csv_files(data_dir)
    pdf_docs = load_pdf_files(data_dir)

    all_documents = csv_docs + pdf_docs

    if not all_documents:
        print("\n❌ No documents loaded! Please add CSV or PDF files to the data directory.")
        return None

    print(f"\n✅ Total documents loaded: {len(all_documents)}")
    return all_documents


# ==========================
# LLM + Embeddings
# ==========================

def setup_llm_and_embeddings():
    """Configure LLM and embeddings using LlamaIndex Settings."""
    print("\n🔧 Setting up Gemini LLM and Embeddings...")

    if not GOOGLE_API_KEY:
        print("❌ GOOGLE_API_KEY is missing. Set it and run again.")
        return False

    try:
        llm = Gemini(
            model="gemini-2.5-flash",
            temperature=0.3,
            api_key=GOOGLE_API_KEY,
        )

        embed_model = GeminiEmbedding(
            model="models/text-embedding-004",
            api_key=GOOGLE_API_KEY,
        )

        Settings.llm = llm
        Settings.embed_model = embed_model
        Settings.chunk_size = 1024
        Settings.chunk_overlap = 20

        print("✅ LLM (gemini-2.5-flash) and Embeddings (text-embedding-004) configured!")
        return True

    except Exception as e:
        print("❌ Error setting up LLM or Embeddings. Check API key and model access.")
        print(f"   Detail: {e}")
        return False


# ==========================
# Pinecone
# ==========================

def initialize_pinecone_index():
    """Initialize Pinecone index and wrap it in a LlamaIndex vector store."""
    print("\n🗄️ Initializing Pinecone index...")

    if not PINECONE_API_KEY:
        print("❌ PINECONE_API_KEY is missing. Set it before running.")
        return None, None

    try:
        pc = Pinecone(api_key=PINECONE_API_KEY)

        existing_indexes = [idx["name"] for idx in pc.list_indexes()]

        # text-embedding-004 -> 768 dimensions
        if PINECONE_INDEX_NAME not in existing_indexes:
            print(f"   Creating Pinecone index '{PINECONE_INDEX_NAME}'...")
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=768,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1",  # set region according to your project
                ),
            )

        index = pc.Index(PINECONE_INDEX_NAME)
        vector_store = PineconeVectorStore(pinecone_index=index)

        print(f"✅ Pinecone initialized with index: {PINECONE_INDEX_NAME}")
        return pc, vector_store

    except Exception as e:
        print("❌ Error initializing Pinecone.")
        print(f"   Detail: {e}")
        return None, None


# ==========================
# Index creation / loading
# ==========================

def create_vector_store_index(documents, vector_store):
    """
    Create or load the vector store index (Pinecone).
    Uses LlamaIndex persistence in PERSIST_DIR.
    """
    print("\n📊 Creating/Loading Vector Store Index...")

    PERSIST_DIR.mkdir(parents=True, exist_ok=True)

    # If metadata exists, try to load index without re-embedding
    if (PERSIST_DIR / "docstore.json").exists():
        print(f"✅ Found LlamaIndex metadata files in {PERSIST_DIR}. Attempting to load index...")
        try:
            storage_context = StorageContext.from_defaults(
                vector_store=vector_store,
                persist_dir=str(PERSIST_DIR),
            )
            index = load_index_from_storage(storage_context)
            print("✅ Successfully loaded existing Vector Store Index! (No new embeddings)")
            return index
        except Exception as e:
            print(f"⚠️ Failed to load index from metadata: {e}. Re-creating index.")

    # If we reach here, we need to create a new index
    if not documents:
        print("❌ No documents provided and no existing index. Cannot create index.")
        print("   Add CSV/PDF files to the data directory and run again.")
        return None

    print("⚠️ Creating/Re-creating Vector Store Index (this will call the embedding model)...")

    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    try:
        index = VectorStoreIndex.from_documents(
            documents,
            storage_context=storage_context,
            show_progress=True,
        )

        index.storage_context.persist(persist_dir=str(PERSIST_DIR))
        print(f"✅ Vector Store Index created and metadata saved to {PERSIST_DIR}!")
        return index

    except HTTPError as e:
        print(f"❌ API Error while creating index: {e}")
        if "429" in str(e):
            print("   DETAIL: Likely quota exceeded on the Gemini API.")
        elif "400" in str(e):
            print("   DETAIL: Possibly invalid API key or bad data format.")
        return None
    except Exception as e:
        print(f"❌ General Error creating index: {e}")
        return None


# ==========================
# Query engine + chat loop
# ==========================

def create_query_engine(index):
    """Create and configure the query engine with a custom prompt."""
    print("\n⚙️ Configuring Query Engine...")

    template = (
        "You are a helpful AI assistant with access to a knowledge base that "
        "includes CSV data and documents. "
        "Use the context information below to answer questions accurately.\n\n"
        "Context Information:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n\n"
        "Instructions:\n"
        "- Answer the question in Kurdish language (Sorani or Kurmanji based on the question)\n"
        "- Use the context provided to give accurate answers\n"
        "- For CSV data, reference specific columns and values in Kurdish\n"
        "- If the answer is not in the context, clearly state that in Kurdish\n"
        "- Be concise but comprehensive\n"
        "- When discussing data, mention relevant statistics or patterns\n"
        "- Always respond in Kurdish regardless of the question language\n\n"
        "Question: {query_str}\n"
        "Answer in Kurdish:"
    )

    qa_template = PromptTemplate(template)

    query_engine = index.as_query_engine(
        text_qa_template=qa_template,
        similarity_top_k=5,
    )

    print("✅ Query Engine configured!")
    return query_engine


def chat_loop(query_engine):
    """Interactive chat loop for continuous conversation."""
    print("\n" + "=" * 60)
    print("CHATBOT READY – type 'quit' or 'exit' to end the session.")
    print("=" * 60 + "\n")

    print("Example queries:")
    print("  - What data is in the CSV?")
    print("  - Show me the columns in the data")
    print("  - What's the summary of the data?\n")

    while True:
        try:
            user_query = input("You: ").strip()

            if not user_query:
                continue

            if user_query.lower() in ["quit", "exit", "bye", "q"]:
                print("Goodbye.")
                break

            print("\nThinking...\n")
            response = query_engine.query(user_query)
            print(f"Bot: {response}\n")

        except KeyboardInterrupt:
            print("\nGoodbye.")
            break
        except Exception as e:
            print(f"❌ Error processing query: {e}\n")


# ==========================
# Main
# ==========================

def main():
    print("\n" + "=" * 60)
    print("GEMINI + PINECONE RAG CHATBOT")
    print("=" * 60 + "\n")

    # 1) LLM + embeddings
    if not setup_llm_and_embeddings():
        return

    # 2) Load documents (for first-time indexing)
    documents = load_all_documents(DATA_DIR)

    # 3) Init Pinecone
    pc, vector_store = initialize_pinecone_index()
    if not vector_store:
        return

    # 4) Create or load index
    index = create_vector_store_index(documents, vector_store)
    if not index:
        return

    # 5) Query engine
    query_engine = create_query_engine(index)

    # 6) Interactive chat
    chat_loop(query_engine)


if __name__ == "__main__":
    main()
