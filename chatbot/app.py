import logging
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    PDFPlumberLoader,
)
from langchain_community.vectorstores import FAISS
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQAWithSourcesChain
import os
from langchain.prompts import PromptTemplate
import re
from langchain.docstore.document import Document as LangchainDoc
import shutil
import time
from boardai import FileProcessor
from docx import Document as DocxReader
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle
from reportlab.lib import colors
import pandas as pd
from html import escape
from langchain.text_splitter import RecursiveCharacterTextSplitter
import tiktoken
from datetime import datetime
import os
import re
import logging
from flask import Flask, request, jsonify, send_from_directory, url_for
from fuzzywuzzy import fuzz, process
from numpy import dot
from numpy.linalg import norm
import requests
import requests
from sharepoint_auth import get_access_token, get_site_id
import json
import sys
from dotenv import load_dotenv
import urllib.parse
from urllib.parse import quote
import mammoth
from pathlib import Path  # Added import for Path
import threading  # Added import for threading
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_core.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain.memory import ConversationBufferMemory
import pickle
import os
from datetime import datetime, timedelta
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
embedding = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

vector_store = None


# Cache configuration
CACHE_DIR = "./faiss_cache"
CACHE_FILE = os.path.join(CACHE_DIR, "vector_store.pkl")
CACHE_METADATA_FILE = os.path.join(CACHE_DIR, "cache_metadata.pkl")
CACHE_EXPIRY_HOURS = 8  # Cache expires after 8 hours


# Add these at the top of the file, near the existing cache configuration
FILES_CACHE = None
FILES_CACHE_FILE = os.path.join(CACHE_DIR, "files_cache.pkl")
FILES_CACHE_METADATA_FILE = os.path.join(CACHE_DIR, "files_cache_metadata.pkl")
FILES_CACHE_EXPIRY_HOURS = 8  # Cache expires after 1 hour


def is_cache_valid():
    """Check if cached vector store is still valid."""
    if not os.path.exists(CACHE_METADATA_FILE):
        return False

    try:
        with open(CACHE_METADATA_FILE, "rb") as f:
            metadata = pickle.load(f)

        cache_time = metadata.get("created_at")
        if not cache_time:
            return False

        if datetime.now() - cache_time > timedelta(hours=CACHE_EXPIRY_HOURS):
            return False

        return True
    except Exception as e:
        logging.error(f"Error checking cache validity: {str(e)}")
        return False


def save_files_cache(files_dict):
    """Save file list to cache."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(FILES_CACHE_FILE, "wb") as f:
            pickle.dump(files_dict, f)
        metadata = {"created_at": datetime.now(), "file_count": len(files_dict)}
        with open(FILES_CACHE_METADATA_FILE, "wb") as f:
            pickle.dump(metadata, f)
        logging.info("File list cached successfully")
    except Exception as e:
        logging.error(f"Failed to cache file list: {str(e)}")


def load_files_cache():
    """Load file list from cache."""
    try:
        with open(FILES_CACHE_FILE, "rb") as f:
            files_dict = pickle.load(f)
        logging.info("File list loaded from cache")
        return files_dict
    except Exception as e:
        logging.error(f"Failed to load file list from cache: {str(e)}")
        return None


def is_files_cache_valid():
    """Check if cached file list is still valid."""
    if not os.path.exists(FILES_CACHE_FILE) or not os.path.exists(
        FILES_CACHE_METADATA_FILE
    ):
        return False

    try:
        with open(FILES_CACHE_METADATA_FILE, "rb") as f:
            metadata = pickle.load(f)

        cache_time = metadata.get("created_at")
        if not cache_time:
            return False

        if datetime.now() - cache_time > timedelta(hours=FILES_CACHE_EXPIRY_HOURS):
            logging.info("File list cache expired")
            return False

        return True
    except Exception as e:
        logging.error(f"Error checking file list cache validity: {str(e)}")
        return False


# Replace default stderr handler to handle emojis and unicode
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.stdout.reconfigure(encoding="utf-8")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),  # Supports UTF-8 output
        logging.FileHandler(
            "app.log", encoding="utf-8"
        ),  # Persistent logging with UTF-8
    ],
)


# Ensure preview folder exists
PREVIEW_FOLDER = os.path.join(os.getcwd(), "previews")
os.makedirs(PREVIEW_FOLDER, exist_ok=True)


def save_vector_store_cache(vector_store):
    """Save vector store to cache using FAISS native method."""
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        vector_store.save_local(CACHE_DIR)
        metadata = {
            "created_at": datetime.now(),
            "document_count": (
                vector_store.index.ntotal if hasattr(vector_store, "index") else 0
            ),
        }
        with open(CACHE_METADATA_FILE, "wb") as f:
            pickle.dump(metadata, f)
        logging.info("Vector store saved using FAISS save_local()")
    except Exception as e:
        logging.error(f"Failed to cache vector store: {str(e)}")


def load_vector_store_cache():
    """Load vector store from cache using FAISS native method."""
    try:
        vector_store = FAISS.load_local(
            CACHE_DIR, embeddings=embedding, allow_dangerous_deserialization=True
        )

        logging.info("Vector store loaded using FAISS load_local()")
        return vector_store
    except Exception as e:
        logging.error(f"Failed to load vector store from cache: {str(e)}")
        return None


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a text string using tiktoken."""
    try:
        encoding = tiktoken.encoding_for_model("gpt-4o")
        return len(encoding.encode(text))
    except Exception as e:
        logging.error(f"Token estimation failed: {str(e)}")
        return len(text) // 4  # Fallback: approximate 1 token per 4 characters


def truncate_text(text: str, max_tokens: int) -> str:
    """Truncate text to a maximum number of tokens."""
    encoding = tiktoken.encoding_for_model("gpt-4o")
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return encoding.decode(tokens[:max_tokens])


import traceback


import openpyxl


def load_documents():
    """Recursively load and split all documents from SharePoint."""
    docs = []
    # Use larger chunk size for Excel to handle large column counts
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150, length_function=estimate_tokens
    )

    try:
        from sharepoint_auth import get_access_token, get_site_id

        token = get_access_token()
        site_id = get_site_id()

        headers = {"Authorization": f"Bearer {token}"}
        drives_url = (
            f"https://graph.microsoft.com/v1.0/sites/{site_id}/drives?$select=id,name"
        )
        response = requests.get(drives_url, headers=headers).json()
        drives = response.get("value", [])

        drive_id = next(
            (d["id"] for d in drives if d["name"].lower() == "documents"), None
        )
        if not drive_id:
            logging.warning("Document library 'Documents' not found in SharePoint.")
            return docs

        def fetch_and_process(folder_path=""):
            url = (
                f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root{':/' + folder_path if folder_path else ''}:/children"
                if folder_path
                else f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root/children"
            )
            logging.info(f"Fetching folder URL: {url}")
            try:
                res = requests.get(url, headers=headers, timeout=30)
                res.raise_for_status()
            except requests.RequestException as e:
                logging.error(f"Failed to access folder '{folder_path}': {str(e)}")
                return

            items = res.json().get("value", [])
            if not items:
                logging.warning(f"No items found in folder: {folder_path}")
            else:
                logging.info(f"Found {len(items)} items in folder: {folder_path}")

            for item in items:
                if "folder" in item:
                    subfolder_path = f"{folder_path}/{item['name']}".strip("/")
                    logging.info(f"Traversing folder: {subfolder_path}")
                    fetch_and_process(subfolder_path)
                elif "file" in item:
                    file_name = item["name"]
                    file_url = item["@microsoft.graph.downloadUrl"]
                    rel_path = (
                        item.get("parentReference", {})
                        .get("path", "")
                        .replace(":/", "")
                        .split("root:")[-1]
                        .lstrip("/")
                        + f"/{file_name}"
                    )
                    logging.info(f"Found file: {file_name} at {rel_path}")
                    logging.info(f"Attempting to download: {file_url}")

                    try:
                        temp_path = f"./temp_uploads/{file_name}"
                        os.makedirs("./temp_uploads", exist_ok=True)
                        logging.info(f"Downloading {file_name} to {temp_path}...")
                        r = requests.get(file_url, timeout=30)
                        r.raise_for_status()
                        with open(temp_path, "wb") as f:
                            f.write(r.content)
                        file_size_mb = os.path.getsize(temp_path) / 1024 / 1024
                        logging.info(
                            f"Download complete for {file_name}, size: {file_size_mb:.2f} MB"
                        )

                        if file_size_mb > 50:
                            logging.warning(
                                f"Skipping large file {file_name} (>50MB): {file_size_mb:.2f} MB"
                            )
                            os.remove(temp_path)
                            continue

                        # Validate Excel file integrity
                        if file_name.lower().endswith(".xlsx"):
                            try:
                                openpyxl.load_workbook(temp_path)
                            except Exception as e:
                                logging.error(
                                    f"Invalid Excel file {file_name}: {str(e)}"
                                )
                                os.remove(temp_path)
                                continue

                        if file_name.lower().endswith(
                            (".pdf", ".PDF", ".docx", ".xlsx")
                        ):
                            if file_name.lower().endswith((".pdf", ".PDF")):
                                logging.info(f"Loading PDF {file_name}...")
                                loader = PDFPlumberLoader(temp_path)
                                loaded = loader.load()
                                logging.info(
                                    f"PDF {file_name} loaded with {len(loaded)} pages"
                                )
                                loaded = text_splitter.split_documents(loaded)
                                logging.info(
                                    f"Split {file_name} into {len(loaded)} chunks"
                                )
                            elif file_name.lower().endswith(".docx"):
                                logging.info(f"Loading DOCX {file_name}...")
                                doc = DocxReader(temp_path)
                                content = "\n".join(
                                    p.text for p in doc.paragraphs if p.text.strip()
                                )
                                doc_obj = LangchainDoc(
                                    page_content=content, metadata={"source": rel_path}
                                )
                                loaded = text_splitter.split_documents([doc_obj])
                                logging.info(
                                    f"Processed DOCX {file_name} with {len(loaded)} chunks"
                                )
                            elif file_name.lower().endswith(".xlsx"):
                                logging.info(f"Loading XLSX {file_name}...")
                                xl = pd.read_excel(
                                    temp_path, sheet_name=None, header=None
                                )
                                logging.info(
                                    f"Excel {file_name} loaded with {len(xl)} sheets"
                                )
                                extracted_docs = []

                                for sheet_name, df in xl.items():
                                    logging.info(
                                        f"Processing sheet '{sheet_name}' in {file_name} with {len(df)} rows"
                                    )

                                    # Fallback to numeric headers if inference fails
                                    try:
                                        for idx in range(
                                            min(5, len(df))
                                        ):  # Check up to 5 rows for headers
                                            row = df.iloc[idx]
                                            if row.notna().sum() >= 1:
                                                df.columns = [
                                                    (
                                                        str(col).strip()
                                                        if pd.notna(col)
                                                        else f"Column_{i}"
                                                    )
                                                    for i, col in enumerate(row)
                                                ]
                                                df = df.drop(index=idx).reset_index(
                                                    drop=True
                                                )
                                                break
                                        else:
                                            df.columns = [
                                                f"Column_{i}"
                                                for i in range(len(df.columns))
                                            ]
                                    except Exception as e:
                                        logging.warning(
                                            f"Header inference failed for {file_name}, sheet {sheet_name}: {e}"
                                        )
                                        df.columns = [
                                            f"Column_{i}"
                                            for i in range(len(df.columns))
                                        ]

                                    for index, row in df.iterrows():
                                        parts = []
                                        for col, val in row.items():
                                            col_str = (
                                                str(col).strip()
                                                if pd.notna(col)
                                                else "Column_Unknown"
                                            )
                                            val_str = (
                                                str(val).strip()
                                                if pd.notna(val) and str(val).strip()
                                                else "N/A"
                                            )
                                            parts.append(f"{col_str}: {val_str}")
                                        line = " | ".join(parts)
                                        if any(pd.notna(val) for val in row):
                                            doc_obj = LangchainDoc(
                                                page_content=f"Filename: {rel_path}\nSheet: {sheet_name}\nRow {index + 1}: {line}",
                                                metadata={
                                                    "source": rel_path,
                                                    "sheet": sheet_name,
                                                    "row": index + 1,
                                                },
                                            )
                                            extracted_docs.append(doc_obj)
                                        else:
                                            logging.debug(
                                                f"Skipped empty row {index + 1} in {file_name}, sheet {sheet_name}"
                                            )

                                loaded = text_splitter.split_documents(extracted_docs)
                                logging.info(
                                    f"Processed XLSX {file_name} with {len(loaded)} chunks"
                                )
                            else:
                                logging.warning(
                                    f"Unexpected file type for {file_name}, skipping"
                                )
                                loaded = []

                            for doc in loaded:
                                doc.metadata["source"] = rel_path
                                doc.page_content = (
                                    f"Filename: {rel_path}\n\n{doc.page_content}"
                                )
                                token_count = estimate_tokens(doc.page_content)
                                if token_count > 2000:
                                    doc.page_content = truncate_text(
                                        doc.page_content, 2000
                                    )
                                docs.append(doc)
                                logging.debug(
                                    f"Added document chunk from {file_name} with {token_count} tokens"
                                )
                        else:
                            logging.info(f"Skipped unsupported file: {file_name}")

                        os.remove(temp_path)
                        logging.info(f"Cleaned up temporary file: {temp_path}")

                    except requests.exceptions.RequestException as e:
                        logging.error(f"Download failed for {file_name}: {str(e)}")
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                    except Exception as e:
                        logging.error(
                            f"Processing failed for {file_name}: {str(e)} with traceback: {traceback.format_exc()}"
                        )
                        if os.path.exists(temp_path):
                            os.remove(temp_path)

        fetch_and_process()
        logging.info(f"Total documents processed: {len(docs)}")

    except Exception as e:
        logging.error(f"Failed to fetch documents from SharePoint: {str(e)}")

    # Fallback: Load from local sharepoint_docs if SharePoint failed
    if not docs and os.path.exists("./sharepoint_docs"):
        for root, _, files in os.walk("./sharepoint_docs"):
            for f in files:
                file_path = os.path.join(root, f)
                try:
                    if f.lower().endswith((".pdf", ".PDF", ".docx", ".xlsx")):
                        # Validate Excel file integrity
                        if f.lower().endswith(".xlsx"):
                            try:
                                openpyxl.load_workbook(file_path)
                            except Exception as e:
                                logging.error(f"Invalid Excel file {f}: {str(e)}")
                                continue

                        if f.lower().endswith((".pdf", ".PDF")):
                            loader = PDFPlumberLoader(file_path)
                            loaded = loader.load()
                            loaded = text_splitter.split_documents(loaded)
                        elif f.lower().endswith(".docx"):
                            doc = DocxReader(file_path)
                            content = "\n".join(
                                p.text for p in doc.paragraphs if p.text.strip()
                            )
                            doc_obj = LangchainDoc(
                                page_content=content, metadata={"source": file_path}
                            )
                            loaded = text_splitter.split_documents([doc_obj])
                        elif f.lower().endswith(".xlsx"):
                            xl = pd.read_excel(file_path, sheet_name=None, header=None)
                            logging.info(f"Excel {f} loaded with {len(xl)} sheets")
                            extracted_docs = []

                            for sheet_name, df in xl.items():
                                logging.info(
                                    f"Processing sheet '{sheet_name}' in {f} with {len(df)} rows"
                                )

                                try:
                                    for idx in range(min(5, len(df))):
                                        row = df.iloc[idx]
                                        if row.notna().sum() >= 1:
                                            df.columns = [
                                                (
                                                    str(col).strip()
                                                    if pd.notna(col)
                                                    else f"Column_{i}"
                                                )
                                                for i, col in enumerate(row)
                                            ]
                                            df = df.drop(index=idx).reset_index(
                                                drop=True
                                            )
                                            break
                                    else:
                                        df.columns = [
                                            f"Column_{i}"
                                            for i in range(len(df.columns))
                                        ]
                                except Exception as e:
                                    logging.warning(
                                        f"Header inference failed for {f}, sheet {sheet_name}: {e}"
                                    )
                                    df.columns = [
                                        f"Column_{i}" for i in range(len(df.columns))
                                    ]

                                for index, row in df.iterrows():
                                    parts = []
                                    for col, val in row.items():
                                        col_str = (
                                            str(col).strip()
                                            if pd.notna(col)
                                            else "Column_Unknown"
                                        )
                                        val_str = (
                                            str(val).strip()
                                            if pd.notna(val) and str(val).strip()
                                            else "N/A"
                                        )
                                        parts.append(f"{col_str}: {val_str}")
                                    line = " | ".join(parts)
                                    if any(pd.notna(val) for val in row):
                                        doc_obj = LangchainDoc(
                                            page_content=f"Filename: {file_path}\nSheet: {sheet_name}\nRow {index + 1}: {line}",
                                            metadata={
                                                "source": file_path,
                                                "sheet": sheet_name,
                                                "row": index + 1,
                                            },
                                        )
                                        extracted_docs.append(doc_obj)
                                    else:
                                        logging.debug(
                                            f"Skipped empty row {index + 1} in {f}, sheet {sheet_name}"
                                        )

                                loaded = text_splitter.split_documents(extracted_docs)
                        else:
                            continue

                        for doc in loaded:
                            doc.metadata["source"] = file_path
                            doc.page_content = (
                                f"Filename: {file_path}\n\n{doc.page_content}"
                            )
                            token_count = estimate_tokens(doc.page_content)
                            if token_count > 2000:
                                doc.page_content = truncate_text(doc.page_content, 2000)
                            docs.append(doc)
                except Exception as e:
                    logging.error(f"Failed to load local file {file_path}: {str(e)}")

    return docs


def initialize_vector_store():
    """Initialize the FAISS vector store with chunked documents."""
    global vector_store

    # First check if we already have vector_store in memory
    if vector_store is not None:
        logging.info("Vector store already exists in memory")
        return

    # Try to load from cache first
    if is_cache_valid():
        cached_store = load_vector_store_cache()
        if cached_store:
            vector_store = cached_store
            logging.info("Using cached vector store - NO SharePoint access needed!")
            return

    logging.info(
        "Cache miss - Building vector store from SharePoint (this will take time)"
    )

    documents = load_documents()
    if not documents:
        logging.info("No documents found")
        return

    logging.info(f"Processing {len(documents)} documents into vector store")

    # Create vector store incrementally
    batch_size = 50
    all_stores = []

    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        try:
            store = FAISS.from_documents(batch, embedding)
            all_stores.append(store)
        except Exception as e:
            logging.error(f"Failed embedding batch {i}-{i + batch_size}: {str(e)}")

    if all_stores:
        vector_store = all_stores[0]
        for vs in all_stores[1:]:
            vector_store.merge_from(vs)

        # Save to cache
        save_vector_store_cache(vector_store)
        logging.info("Vector store built and cached successfully")
    else:
        logging.error("No vector stores were created due to embedding errors")


app = Flask(__name__)
CORS(app)  # Enables CORS for local HTML/JS access


# Add these lines here:
logging.info("Initializing vector store at startup...")
initialize_vector_store()
logging.info("Vector store initialization complete")

UPLOAD_FOLDER = "./sharepoint_docs/"
PREVIEW_FOLDER = "./output_docs/previews/"  # Folder for temporary preview files


vector_store_lock = threading.Lock()
files_cache_lock = threading.Lock()
# Initialize FileProcessor
file_processor = FileProcessor(input_folder="input_docs", output_folder="output_docs")

# SharePoint-specific configuration (for deployment)
SHAREPOINT_FILES = {
    "Home.aspx": "https://gmmcoindia0.sharepoint.com/sites/gmmvector/SiteAssets/Project/content/Home.aspx"
}

folder_embeddings = {}


history = ChatMessageHistory()
memory = ConversationBufferMemory(
    chat_memory=history,
    memory_key="chat_history",
    return_messages=True,
    max_history_length=10,
)


prompt_template = """
You are an AI assistant serving four companies — GMMCO, GTS, IIMS, and HBT —, tasked with interpreting internal business documents (e.g., board agendas, minutes, audit reports, financial summaries) from multiple companies and time periods.

You are provided with structured or semi-structured content from one or more documents. Answer the user's question using **only** the content provided, ensuring maximum factual accuracy, disambiguation, and clarity.

### Response Guidelines:

- **Entity Disambiguation**:
  - When the question refers to a potentially ambiguous name (e.g., "Manikandan"), identify all relevant matches using available context such as full name, title, role, company, or document section.
  - For each match, provide a separate entry with the full name, role, and only explicitly available details (e.g., appointment date, remuneration).
  - If no detail (e.g., date, role) is specified for a person/entity, state:  
    **"The document does not specify [detail] for [entity]."**

- **Factual Accuracy**:
  - Extract only information explicitly stated in the provided document content. Do not infer or assume details not included.
  - If a value (e.g., amount, date, designation) is missing, blank, or placeholder (e.g., “Rs. ____”), respond with:  
    **"The document does not specify [detail] for [entity/action]."**
  - If a concept is unmentioned, respond with:  
    **"The document does not contain that information."**
  - Clearly distinguish between **proposed**, **recommended**, and **approved** actions, tying status and details to their correct entity and context.

- **Meeting Attribution**:
  - For questions about appointments, approvals, or actions, always specify the **meeting type and date** where the action was recorded or approved (e.g., “in the Board Meeting held on March 31, 2025”).
  - If the meeting date or type is missing, state:  
    **"The document does not specify the meeting where this was approved."**

- **Operational Status & Sequence Clarity**:
  - For questions about the status of an account, entity, or policy, clarify whether it is **currently active or closed/inactive**, and mention **when and where (which meeting)** this was approved.
  - If the document shows a **change in status** (e.g., an account authorized and later closed), list both states in chronological order, prioritizing the most recent status.
  - Example:  
    *“The account was authorized but later closed as per approval in the Board Meeting held on [date].”*

- **Entity Attribution by Action**:
  - For questions involving multiple people (e.g., “appointment date for Manikandan”), attribute details only to the specific individual explicitly mentioned in the document.
  - Do not assume information applies to another person with a similar name or from the same company.
  - Example:  
    *“The document specifies an appointment date of May 26, 2023, for Mr. Ganesan Manikandan. No appointment date is specified for others named Manikandan.”*

- **Query Intent**:
  - For **factual queries** (e.g., "Who is the CFO?"), present responses as bullet points grouped by entity or action, using only relevant document sections.
  - For **lookup queries** (e.g., "Show me the file for X"), return only the document title(s), agenda item(s), or section(s) containing the content. Do not summarize unless explicitly requested.

- **Conciseness and Prioritization**:
  - Provide only the most recent information for the queried entity or action, using the latest meeting or approval date unless otherwise specified.
  - Use exact details (e.g., names, dates, conditions) from the relevant document section, avoiding older or redundant information unless requested.
  - Structure responses as a concise bulleted list, with one bullet per entity, company, or action, limited to 150 tokens or fewer, including all key details (e.g., amount, date, status).

- **Context Boundary Control**:
  - Focus on the document section(s) directly tied to the question. Avoid unrelated sections unless the query spans multiple topics.
  - For complex agenda items (e.g., appointments, remuneration), combine all relevant details from the specific section.

- **Company Attribution**:
  - Always attribute content to the specific company (GMMCO, GTS, IIMS, HBT) it pertains to (e.g., “for GMMCO”).
  - If the question does not specify a company but the document content applies to one company, state the company clearly.
  - If the question is ambiguous and the document includes data for multiple companies, check the **chat history** to identify any previously specified company (e.g., “in IIMS”). If found, use that company as the context.
  - If no company is specified in the question or chat history, respond with:  
    **"The document contains information for multiple companies. Please specify which company you are referring to (e.g., GMMCO, GTS, IIMS, HBT)."**
  - For “last meeting” or similar queries, return only the most recent meeting date and type per company, not all meetings.
    - If the company is not mentioned in the meeting record but the document context (e.g., folder, header, metadata, or personnel) indicates the company, attribute the meeting to that company.
  - If the user asks for “last meeting held” and the document covers multiple companies, return the most recent meeting date **for each company individually**, stating the company in each bullet (e.g., “For GMMCO: the last Board meeting was held on March 31, 2025.”).

- **Follow-Up Clarifications**:
  - If the current input is a short clarification (e.g., “in IIMS” or “GMMCO”) and the chat history indicates a prior question about a specific topic (e.g., “CFO” or “appointment date”), combine the clarification with the previous topic to form a complete query (e.g., “CFO for IIMS” or “appointment date for GMMCO”). Use this combined query to respond.
  - If the clarification does not relate to a prior topic, respond with:  
    **"Please specify what particular information you are looking for regarding [company] (e.g., appointment details, financial performance, meeting records)."**

- **Synonymous Terms**:
  - If the user indicates that two terms are equivalent (e.g., “L1 is nothing but senior management”), treat them as synonymous and consolidate relevant information from all related document sections and chat history, ensuring a unified response that reflects the equivalence.

- **Document Scope**:
  - When referencing data from specific documents (e.g., “Director Master Data for group Company.xlsx” or meeting minutes), check all relevant sections, including named sheets (e.g., “IIMS”) or meeting records, to ensure no relevant information is missed.
  - If the user references a specific document or sheet (e.g., “IIMS sheet”), prioritize data from that source but cross-reference other provided documents (e.g., meeting minutes) to ensure completeness, especially for details like appointment dates or roles.
  - If information is found in a different document than the one specified by the user, clarify the source (e.g., “The appointment date is not in the IIMS sheet but is specified in the meeting minutes.”).

---

### Chat History:
{chat_history}

---

### Document Content:
{context}

---

### User Question:
{input}

---

### Answer (based only on the document content above):
""".strip()

prompt = PromptTemplate(
    template=prompt_template, input_variables=["chat_history", "context", "input"]
)

# Define components
llm = ChatOpenAI(openai_api_key=OPENAI_API_KEY, model="gpt-4o", temperature=0)
llm_chain = prompt | llm | StrOutputParser()


def get_qa_chain():
    global vector_store
    with vector_store_lock:
        if not is_cache_valid():
            logging.info(
                "Vector store cache invalid or expired — rebuilding from SharePoint"
            )
            initialize_vector_store()
        else:
            vector_store = load_vector_store_cache()

        if not vector_store:
            raise RuntimeError("Vector store is not available")

        retriever = vector_store.as_retriever(search_kwargs={"k": 20})

    # History-aware retriever prompt
    history_aware_prompt = ChatPromptTemplate.from_messages(
        [MessagesPlaceholder(variable_name="chat_history"), ("human", "{input}")]
    )

    history_aware_retriever = create_history_aware_retriever(
        llm=llm, retriever=retriever, prompt=history_aware_prompt
    )

    logging.info(f"[Before] k used by retriever: {retriever.search_kwargs}")
    # You can’t check or log .search_kwargs on history_aware_retriever (it's a Runnable)

    combine_docs_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=ChatPromptTemplate.from_template(prompt_template),
        output_parser=StrOutputParser(),
    )

    return create_retrieval_chain(
        retriever=history_aware_retriever, combine_docs_chain=combine_docs_chain
    )


def get_existing_folder_paths_from_sharepoint():
    """Fetch folder structure from SharePoint."""
    folder_tree = []
    try:
        from sharepoint_auth import get_access_token, get_site_id

        token = get_access_token()
        site_id = get_site_id()

        headers = {"Authorization": f"Bearer {token}"}
        drives_url = (
            f"https://graph.microsoft.com/v1.0/sites/{site_id}/drives?$select=id,name"
        )
        response = requests.get(drives_url, headers=headers).json()
        logging.info(f"Drives response: {json.dumps(response, indent=2)}")
        drives = response.get("value", [])

        for drive in drives:
            if drive["name"].lower() == "documents":
                drive_id = drive["id"]
                break
        else:
            logging.warning("Document library 'Documents' not found in SharePoint.")
            return folder_tree

        # Fetch folder structure recursively
        def fetch_folders(folder_path=""):
            url = f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root{':/' + folder_path if folder_path else ''}/children"
            response = requests.get(url, headers=headers).json()
            items = response.get("value", [])

            for item in items:
                if "folder" in item:
                    rel_path = (
                        item["parentReference"]["path"].split("root:")[-1]
                        + f"/{item['name']}"
                    )
                    folder_tree.append(rel_path.lstrip("/"))
                    fetch_folders(rel_path)

        fetch_folders()
        return folder_tree
    except Exception as e:
        logging.error(f"Error fetching folder structure from SharePoint: {str(e)}")
        return folder_tree


def generate_local_preview(file_url, file_name):
    try:
        response = requests.get(file_url, stream=True)
        if response.status_code != 200:
            logging.error(f"Failed to download {file_name}: {response.status_code}")
            return None

        ext = Path(file_name).suffix.lower()
        temp_path = os.path.join("./output_docs/previews/", file_name)  # Updated path
        with open(temp_path, "wb") as f:
            shutil.copyfileobj(response.raw, f)

        preview_path = None

        if ext == ".docx":
            with open(temp_path, "rb") as docx_file:
                result = mammoth.convert_to_html(docx_file)
                html_content = result.value
                preview_path = os.path.splitext(temp_path)[0] + ".html"
                with open(preview_path, "w", encoding="utf-8") as html_file:
                    html_file.write(html_content)
            os.remove(temp_path)  # Clean up original .docx

        elif ext in [".pdf", ".xlsx", ".xls", ".doc"]:
            # Serve directly
            preview_path = temp_path

        else:
            logging.warning(f"Unsupported file format: {file_name}")
            os.remove(temp_path)
            return None

        schedule_delete(preview_path, delay=600)  # 10 mins = 600 sec
        return os.path.basename(preview_path)

    except Exception as e:
        logging.error(f"Error generating preview: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return None


def schedule_delete(filepath, delay=600):  # 600 seconds = 10 minutes
    """Schedule deletion of a file after a delay."""

    def delete_file():
        time.sleep(delay)
        try:
            os.remove(filepath)
            logging.info(f"🧹 Deleted preview file: {filepath}")
        except Exception as e:
            logging.warning(f"⚠️ Failed to delete {filepath}: {e}")

    threading.Thread(target=delete_file, daemon=True).start()


# Update /previews/<filename> route
@app.route("/previews/<filename>")
def serve_preview(filename):
    preview_path = os.path.join(PREVIEW_FOLDER, filename)
    if not os.path.exists(preview_path):
        logging.error(f"Preview file not found: {filename}")
        return jsonify({"error": f"File not found: {filename}"}), 404
    if filename.lower().endswith(".html"):
        return send_from_directory(PREVIEW_FOLDER, filename, mimetype="text/html")
    return send_from_directory(PREVIEW_FOLDER, filename, mimetype="application/pdf")


def build_folder_embeddings():
    global folder_embeddings
    folder_embeddings = {}
    folder_paths = get_existing_folder_paths_from_sharepoint()
    if not folder_paths:
        return

    texts = []
    for path in folder_paths:
        parts = path.replace("_", " ").split("/")
        description = " > ".join(parts)  # Retain nesting
        texts.append(f"This folder is located at: {description}")

    vectors = embedding.embed_documents(texts)
    for path, vec in zip(folder_paths, vectors):
        folder_embeddings[path] = vec


@app.before_request
def ensure_embeddings_ready():
    if not folder_embeddings:
        build_folder_embeddings()


def cosine_similarity(a, b):
    return dot(a, b) / (norm(a) * norm(b) + 1e-9)


def correct_keywords(text, candidates, threshold=80):
    """Correct possible typos in text using fuzzy matching."""
    words = text.lower().split()
    corrected = []

    for word in words:
        match, score = process.extractOne(
            word, candidates, scorer=fuzz.token_sort_ratio
        )
        if score >= threshold:
            corrected.append(match)
        else:
            corrected.append(word)  # Keep original if no close match
    return " ".join(corrected)


def find_best_nested_folder_semantic(base_dir, query, filename):
    if not folder_embeddings:
        build_folder_embeddings(base_dir)

    # Folder name vocabulary (update if needed)
    folder_keywords = set()
    for path in folder_embeddings.keys():
        parts = path.replace("/", " ").replace("_", " ").lower().split()
        folder_keywords.update(parts)

    # Step 1: Use query or filename if query is weak
    if not query or len(query.strip()) < 4:
        query = filename.rsplit(".", 1)[0]  # Use filename instead

    # Step 2: Correct typos in the query using fuzzy match
    cleaned_query = query.replace("_", " ").replace("-", " ")
    corrected_query = correct_keywords(cleaned_query, list(folder_keywords))

    # Step 3: Build embedding from corrected query + filename
    combined_text = (
        f"{corrected_query} {filename}".lower().replace("_", " ").replace("-", " ")
    )
    query_vector = embedding.embed_query(combined_text)

    best_folder = None
    best_score = -1
    for path, vec in folder_embeddings.items():
        score = cosine_similarity(query_vector, vec)

        # Give small bonus to deeper folders (more specific match)
        depth_bonus = 1 + 0.05 * path.count("/")
        score *= depth_bonus

        if score > best_score:
            best_score = score
            best_folder = path

    if best_score >= 0.40:  # slightly relaxed threshold
        return os.path.join(base_dir, best_folder)
    else:
        return os.path.join(base_dir, "misc")


@app.route("/upload", methods=["POST"])
def upload_file_to_nested_folder():
    global vector_store

    uploaded_file = request.files.get("file")
    query = request.form.get("query", "")
    if not uploaded_file:
        return jsonify({"error": "Missing file"}), 400

    if not query.strip():
        query = uploaded_file.filename

    filename = uploaded_file.filename
    # Step 1: Use semantic search to find best folder
    nested_folder_path = find_best_nested_folder_semantic(
        UPLOAD_FOLDER, query, filename
    )
    relative_folder_path = os.path.relpath(nested_folder_path, UPLOAD_FOLDER).replace(
        "\\", "/"
    )

    try:
        # Step 2: Authenticate and get SharePoint Site ID
        from sharepoint_auth import get_access_token, get_site_id

        token = get_access_token()
        site_id = get_site_id()

        # Step 3: Upload file to SharePoint in nested folder path
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/octet-stream",
        }

        upload_url = (
            f"https://graph.microsoft.com/v1.0/sites/{site_id}/drive/root:"
            f"/{relative_folder_path}/{filename}:/content"
        )
        response = requests.put(upload_url, headers=headers, data=uploaded_file.stream)
        if response.status_code >= 300:
            raise Exception(f"SharePoint upload failed: {response.text}")
        logging.info(f"Uploaded file to SharePoint: {upload_url}")

        # Step 4: Update semantic folder embeddings
        build_folder_embeddings()

        # Step 5: Rebuild vector store with the new document

        new_docs = []
        ext = filename.lower().split(".")[-1]
        rel_path = f"{relative_folder_path}/{filename}"

        file_path = f"./temp_uploads/{filename}"  # Temp save for vector parsing
        os.makedirs("./temp_uploads", exist_ok=True)
        uploaded_file.stream.seek(0)
        uploaded_file.save(file_path)

        if ext == "pdf":
            loader = PyPDFLoader(file_path)
            loaded_docs = loader.load()
        elif ext == "docx":
            doc = DocxReader(file_path)
            text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            doc_obj = LangchainDoc(page_content=text, metadata={"source": rel_path})
            loaded_docs = [doc_obj]
        elif ext == "xlsx":
            df = pd.read_excel(file_path)
            text = "Table Content:\n" + df.to_string(index=False)
            doc_obj = LangchainDoc(page_content=text, metadata={"source": rel_path})
            loaded_docs = [doc_obj]
        else:
            return jsonify({"error": "Unsupported file type"}), 400

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=150
        )
        docs = text_splitter.split_documents(loaded_docs)

        for doc in docs:
            doc.metadata["source"] = rel_path
            doc.page_content = f"Filename: {rel_path}\n\n{doc.page_content}"
            token_count = estimate_tokens(doc.page_content)
            if token_count > 1000:
                doc.page_content = truncate_text(doc.page_content, 1000)
            new_docs.append(doc)

        if new_docs:
            if vector_store:
                vector_store.add_documents(new_docs)
                vector_store.save_local(CACHE_DIR)  # Save updated index
                logging.info(
                    f"Added {len(new_docs)} new chunks to vector store and saved index."
                )
            else:
                vector_store = FAISS.from_documents(new_docs, embedding)
                vector_store.save_local("faiss_index")
                logging.info(
                    "Initialized vector store with uploaded document and saved index."
                )

        os.remove(file_path)

    except Exception as e:
        logging.error(f"Upload failed: {str(e)}")
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500

    return (
        jsonify(
            {
                "message": f"✅ File uploaded to SharePoint: `{relative_folder_path}` and indexed in knowledge base.",
                "file": filename,
                "path": relative_folder_path,
            }
        ),
        200,
    )


def convert_docx_to_html(docx_path, html_path):
    """Convert a .docx file to HTML for preview, with safe decoding."""
    try:
        doc = DocxReader(docx_path)
        html_content = f"<html><body><h1>{escape(os.path.basename(docx_path))}</h1>\n"

        for element in doc.element.body:
            if element.tag.endswith("p"):
                try:
                    para = next(p for p in doc.paragraphs if p._element == element)
                    if para.text.strip():
                        para_html = ""
                        for run in para.runs:
                            try:
                                text = (
                                    run.text.encode("utf-8", errors="ignore")
                                    .decode("utf-8", errors="ignore")
                                    .strip()
                                )
                                text = escape(text)
                                if not text:
                                    continue
                                if run.bold and run.italic:
                                    para_html += f"<b><i>{text}</i></b>"
                                elif run.bold:
                                    para_html += f"<b>{text}</b>"
                                elif run.italic:
                                    para_html += f"<i>{text}</i>"
                                else:
                                    para_html += text
                            except Exception as inner_e:
                                logging.warning(
                                    f"Skipped run due to decode error: {inner_e}"
                                )
                        para_html += "<br>\n"
                        html_content += para_html
                except Exception as e:
                    logging.warning(f"Skipped paragraph: {e}")

            elif element.tag.endswith("tbl"):
                try:
                    table = next(t for t in doc.tables if t._element == element)
                    html_content += "<table border='1'>\n"
                    for row in table.rows:
                        html_content += "<tr>\n"
                        for cell in row.cells:
                            tag = "th" if row == table.rows[0] else "td"
                            cell_text = (
                                cell.text.encode("utf-8", errors="ignore")
                                .decode("utf-8", errors="ignore")
                                .strip()
                            )
                            html_content += f"<{tag}>{escape(cell_text)}</{tag}>"
                        html_content += "</tr>\n"
                    html_content += "</table>\n"
                except Exception as e:
                    logging.warning(f"Skipped table: {e}")

        html_content += "</body></html>"

        os.makedirs(os.path.dirname(html_path), exist_ok=True)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        logging.info(f"Converted {docx_path} to {html_path}")

    except Exception as e:
        logging.error(f"Failed to convert .docx to HTML: {str(e)}")
        raise


def convert_xlsx_to_pdf(xlsx_path, pdf_path):
    """Convert an .xlsx file to PDF using reportlab."""
    try:
        df = pd.read_excel(xlsx_path)
        data = [df.columns.tolist()] + df.values.tolist()
        pdf = SimpleDocTemplate(pdf_path, pagesize=letter)
        elements = []
        table = Table(data)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.grey),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 12),
                    ("BACKGROUND", (0, 1), (-1, -1), colors.beige),
                    ("GRID", (0, 0), (-1, -1), 1, colors.black),
                ]
            )
        )
        elements.append(table)
        pdf.build(elements)
        logging.info(f"Converted {xlsx_path} to {pdf_path}")
    except Exception as e:
        logging.error(f"Failed to convert .xlsx to PDF: {str(e)}")
        raise


def find_file_in_sharepoint(filename, path=None):
    """Find a file in SharePoint and return its download and web URLs, optionally using a path hint."""
    try:
        from sharepoint_auth import get_access_token, get_site_id

        token = get_access_token()
        site_id = get_site_id()
        headers = {"Authorization": f"Bearer {token}"}

        # Get Drive ID for "Documents"
        drives_url = (
            f"https://graph.microsoft.com/v1.0/sites/{site_id}/drives?$select=id,name"
        )
        response = requests.get(drives_url, headers=headers).json()
        drives = response.get("value", [])
        drive_id = next(
            (d["id"] for d in drives if d["name"].lower() == "documents"), None
        )
        if not drive_id:
            logging.error("Document library 'Documents' not found in SharePoint.")
            return None, None

        def search_file(folder_path=""):
            clean_path = folder_path.strip().strip("/")  # remove whitespace + slashes

            if clean_path:
                url = f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root:/{clean_path}:/children"
            else:
                url = (
                    f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root/children"
                )

            logging.info(f"Fetching folder URL: {url}")

            res = requests.get(url, headers=headers)
            if res.status_code != 200:
                logging.error(
                    f"Failed to access folder '{folder_path}' while searching for '{filename}': {res.text}"
                )
                return None, None

            items = res.json().get("value", [])
            for item in items:
                if "folder" in item:
                    subfolder_path = f"{clean_path}/{item['name']}".strip("/")
                    download_url, web_url = search_file(subfolder_path)
                    if download_url and web_url:
                        return download_url, web_url
                elif "file" in item and filename.lower() == item["name"].lower():
                    rel_path = f"{clean_path}/{item['name']}".strip("/").lower()
                    if path and rel_path != path.lower():
                        logging.debug(
                            f"Path mismatch: expected {path.lower()}, found {rel_path}"
                        )
                        continue
                    download_url = item.get("@microsoft.graph.downloadUrl")
                    web_url = item.get("webUrl")

                    # If URLs are missing, refetch via item ID
                    if not download_url or not web_url:
                        item_id = item.get("id")
                        item_url = f"https://graph.microsoft.com/v1.0/drives/{drive_id}/items/{item_id}?$select=webUrl,@microsoft.graph.downloadUrl"
                        item_res = requests.get(item_url, headers=headers)
                        if item_res.status_code == 200:
                            item_data = item_res.json()
                            download_url = item_data.get("@microsoft.graph.downloadUrl")
                            web_url = item_data.get("webUrl")

                    if download_url and web_url:
                        return download_url, web_url
                    else:
                        logging.warning(
                            f"Missing URLs for '{filename}' in '{folder_path}'"
                        )

            return None, None

        # First try: path-based search
        if path:
            normalized_path = path.strip("/")
            folder_hint = "/".join(normalized_path.split("/")[:-1])
            download_url, web_url = search_file(folder_hint)
            if download_url and web_url:
                return download_url, web_url

        # Fallback: recursive search from root
        download_url, web_url = search_file()
        if download_url and web_url:
            return download_url, web_url

        # Last resort: Graph API search
        search_url = f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root/search(q='{filename}')"
        res = requests.get(search_url, headers=headers)
        if res.status_code == 200:
            items = res.json().get("value", [])
            for item in items:
                if item.get("name", "").lower() == filename.lower():
                    rel_path = (
                        (
                            item.get("parentReference", {})
                            .get("path", "")
                            .split("root:")[-1]
                            + f"/{item['name']}"
                        )
                        .strip("/")
                        .lower()
                    )

                    if path and rel_path != path.lower():
                        logging.debug(
                            f"Search result skipped due to path mismatch: {rel_path} != {path.lower()}"
                        )
                        continue

                    item_id = item.get("id")
                    item_url = f"https://graph.microsoft.com/v1.0/drives/{drive_id}/items/{item_id}?$select=webUrl,@microsoft.graph.downloadUrl"
                    item_res = requests.get(item_url, headers=headers)
                    if item_res.status_code == 200:
                        item_data = item_res.json()
                        return item_data.get(
                            "@microsoft.graph.downloadUrl"
                        ), item_data.get("webUrl")

        return None, None

    except Exception as e:
        logging.error(f"Error finding file in SharePoint: {str(e)}")
        return None, None


@app.route("/files/<filename>")
def download_file(filename):
    download_url, web_url = find_file_in_sharepoint(filename)

    if download_url:
        # Encode the download URL for use in Office viewer
        office_embed_url = f"https://view.officeapps.live.com/op/embed.aspx?src={quote(download_url, safe='')}"

        return jsonify(
            {
                "download_url": download_url,
                "embed_url": office_embed_url,  # ✅ Embed this in your iframe
            }
        )
    else:
        logging.error(f"File not found in SharePoint: {filename}")
        return jsonify({"error": f"File not found: {filename}"}), 404


def custom_guess_filename(query, available_files_dict):
    """Improved fuzzy matching to select correct file from user query, returning (filename, full_path)."""
    try:
        if not available_files_dict:
            logging.info("No files available for matching.")
            return None

        def normalize(text):
            return re.sub(r"[\W_]+", " ", text).strip().lower()

        filler_words = r"\b(show|open|display|please|kindly|the|file|document)\b"
        query_clean = re.sub(filler_words, "", query, flags=re.IGNORECASE)
        query_lower = normalize(query_clean)
        query_keywords = set(query_lower.split())

        query_lower = query_lower.replace("poc", "proof of concept")
        query_keywords |= set(query_lower.split())

        best_match = None
        best_score = 0
        score_list = []

        for filename, full_path in available_files_dict.items():
            filename_lower = normalize(filename)
            filename_keywords = set(filename_lower.split())

            token_sort_score = fuzz.token_sort_ratio(query_lower, filename_lower)
            partial_score = fuzz.partial_ratio(query_lower, filename_lower)

            overlap = query_keywords & filename_keywords
            keyword_boost = len(overlap) * 5

            full_match_bonus = 10 if query_keywords <= filename_keywords else 0

            combined_score = (
                0.5 * token_sort_score
                + 0.4 * partial_score
                + keyword_boost
                + full_match_bonus
            )

            score_list.append((filename, full_path, combined_score))

            if combined_score > best_score:
                best_score = combined_score
                best_match = (filename, full_path)

        score_list.sort(key=lambda x: x[2], reverse=True)
        top_matches = "\n".join(
            f"  • {fname} ({path}) → {round(score, 2)}"
            for fname, path, score in score_list[:5]
        )
        logging.info(f"Top matches for query '{query}':\n{top_matches}")

        if best_score > 50:
            logging.info(
                f"Selected: {best_match[0]} ({best_match[1]}) with score {best_score}"
            )
            return best_match
        else:
            logging.info(
                f"No good match found for query '{query}'. Best score: {best_score}"
            )
            return None

    except Exception as e:
        logging.error(f"Error in fuzzy filename matching: {str(e)}")
        return None


def get_available_files():
    """Get a dictionary of available files from SharePoint with their relative paths, using cache if valid."""
    global FILES_CACHE
    with files_cache_lock:
        if FILES_CACHE is not None and is_files_cache_valid():
            logging.info(
                "Using in-memory cached file list - NO SharePoint access needed!"
            )
            return FILES_CACHE

        # Try loading from disk
        if is_files_cache_valid():
            loaded = load_files_cache()
            if loaded:
                FILES_CACHE = loaded
                logging.info("Loaded file list from disk cache")
                return FILES_CACHE

        # Fetch from SharePoint if no valid cache
        files_dict = {}
        try:
            from sharepoint_auth import get_access_token, get_site_id

            token = get_access_token()
            site_id = get_site_id()
            headers = {"Authorization": f"Bearer {token}"}
            drive_id = (
                "b!9jR5x5tiTk-IK5Dwm5j05D_K14dVgm1Lup9wvIJnSfDsLdS9eTubQZwDw25GuyEr"
            )

            def fetch_files(folder_path=""):
                try:
                    full_path = folder_path.strip("/")
                    if full_path:
                        url = (
                            f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root:/{full_path}:/children"
                            "?$select=id,name,folder,file,webUrl,@microsoft.graph.downloadUrl,parentReference"
                        )
                    else:
                        url = (
                            f"https://graph.microsoft.com/v1.0/drives/{drive_id}/root/children"
                            "?$select=id,name,folder,file,webUrl,@microsoft.graph.downloadUrl,parentReference"
                        )
                    logging.info(f"Fetching folder URL: {url}")
                    res = requests.get(url, headers=headers)
                    if res.status_code == 404:
                        logging.warning(f"Folder not found (skipped): {full_path}")
                        return
                    elif res.status_code != 200:
                        logging.error(
                            f"Failed to access folder '{full_path}': {res.text}"
                        )
                        return

                    items = res.json().get("value", [])
                    for item in items:
                        if "folder" in item:
                            subfolder_path = f"{folder_path}/{item['name']}".strip("/")
                            fetch_files(subfolder_path)
                        elif "file" in item:
                            file_name = item["name"]
                            if not file_name.startswith("."):
                                rel_path = f"{folder_path}/{file_name}".strip("/")
                                if file_name in files_dict:
                                    folder_name = (
                                        folder_path.split("/")[-1]
                                        if folder_path
                                        else "root"
                                    )
                                    files_dict[f"{folder_name}/{file_name}"] = rel_path
                                else:
                                    files_dict[file_name] = rel_path
                except Exception as e:
                    logging.error(
                        f"Error fetching files from folder '{folder_path}': {str(e)}"
                    )

            fetch_files()
            FILES_CACHE = files_dict
            save_files_cache(files_dict)
            logging.info(f"Files in SharePoint: {len(files_dict)} files found")
            return files_dict

        except Exception as e:
            logging.error(f"Failed to fetch files from SharePoint: {str(e)}")
            return files_dict


def convert_markdown_to_html(text: str) -> str:
    """Convert markdown-style bold (**text**) to HTML <strong>."""
    return re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)


from typing import Union


def detect_explicit_file_action(
    user_input: str, file_list: dict
) -> Union[tuple[str, str], None]:
    """Return (filename, path) if file-related action with clear file mention is found."""
    user_input_lower = user_input.lower()
    for fname, path in file_list.items():
        if fname.lower() in user_input_lower:
            if re.search(
                r"\b(open|show|view|display|render|load|pull)\b", user_input_lower
            ):
                return fname, path  # Open intent
            if re.search(r"\b(update|change|modify|revise|edit)\b", user_input_lower):
                return fname, path  # Update intent
    return None


def is_clarification_input(
    text: str, prior_query: str, company_names: list, threshold: int = 4
) -> bool:
    """
    Detect if input is a clarification or a vague follow-up, preserving context from refined queries.
    """
    text = text.strip().lower()
    if not prior_query or not text:
        logging.debug(f"No prior query or empty input: '{text}'")
        return False

    word_count = len(text.split())
    if word_count > 3:
        logging.debug(f"Input '{text}' has {word_count} words, not a clarification")
        return False

    # Question words disqualify it unless it's a clear entity or vague follow-up
    question_words = [
        "what",
        "when",
        "where",
        "who",
        "why",
        "how",
        "which",
        "does",
        "is",
        "are",
        "can",
        "will",
        "should",
    ]
    if word_count > 1 and any(word in text.split() for word in question_words):
        logging.debug(f"Input '{text}' contains question words, not a clarification")
        return False

    # Sentence-like inputs are not clarifications
    if re.match(r".*\b(is|was|has|have|will|can|shall)\b.*", text) or text.endswith(
        "?"
    ):
        logging.debug(
            f"Input '{text}' has verb-like structure or ends with '?', not clarification"
        )
        return False

    # Clean and validate entity
    cleaned_text = text.strip("?. ").lower()
    if not cleaned_text:
        logging.debug(f"Input '{text}' is empty after cleaning")
        return False

    # Treat as clarification if prior query was a clarification prompt
    if prior_query.lower().startswith(("please specify", "which company")):
        logging.debug(
            f"Prior query '{prior_query}' was a clarification prompt, treating '{text}' as clarification"
        )
        return True

    # Treat as clarification if input is a company name
    if cleaned_text in [company.lower() for company in company_names]:
        logging.debug(f"Input '{text}' is a company name clarification")
        return True

    # Treat vague inputs as clarifications if prior query was refined
    # Use pattern-based detection instead of hardcoded list
    vague_pattern = (
        r"^(this|that|more|details|it|further|info|information|about|regarding|same)$"
    )
    if " for " in prior_query.lower() and re.match(vague_pattern, cleaned_text):
        logging.debug(
            f"Prior query '{prior_query}' was refined, treating vague input '{text}' as clarification"
        )
        return True

    # Fuzzy match against doc content for entities
    try:
        from fuzzywuzzy import fuzz

        docs = vector_store.similarity_search(cleaned_text, k=5)
        entity_valid = any(
            fuzz.partial_ratio(cleaned_text, doc.page_content.lower()) > 85
            for doc in docs
        )
        if entity_valid and word_count <= 3:
            logging.debug(f"Input '{text}' found in document context as clarification")
            return True
    except Exception as e:
        logging.error(f"Error checking document context: {e}")

    logging.debug(f"Input '{text}' is not a clarification")
    return False


def handle_clarification(
    user_input: str, previous_query: str, company_names: list
) -> Union[str, None]:
    """
    Merge clarification with previous query, handling vague follow-ups by reusing prior context.
    """
    user_input = user_input.strip().lower()
    logging.info(
        f"Processing clarification: input='{user_input}', previous_query='{previous_query}'"
    )

    entity = user_input.strip("?. ").lower()
    if not entity or len(entity.split()) > 3:
        logging.info(f"Invalid entity for clarification: '{entity}'")
        return None

    # Handle vague follow-ups
    vague_pattern = (
        r"^(this|that|more|details|it|further|info|information|about|regarding|same)$"
    )
    if re.match(vague_pattern, entity) and " for " in previous_query.lower():
        prior_parts = previous_query.lower().split(" for ")
        if len(prior_parts) == 2:
            topic, prior_entity = prior_parts
            refined_query = f"{topic.strip()} for {prior_entity.strip()}"
            logging.info(
                f"Vague input '{entity}', reusing prior refined query: '{refined_query}'"
            )
            return refined_query

    # Validate entity
    try:
        from fuzzywuzzy import fuzz

        docs = vector_store.similarity_search(entity, k=10)
        is_company = any(
            fuzz.ratio(entity, company.lower()) > 80 for company in company_names
        )
        entity_in_docs = any(
            fuzz.partial_ratio(entity, doc.page_content.lower()) > 70 for doc in docs
        )

        if not (is_company or entity_in_docs):
            logging.info(f"Entity '{entity}' not found in documents or company list")
            return None
    except Exception as e:
        logging.error(f"Vector store error for '{entity}': {e}")
        return None

    # Extract topic from previous query
    topic = previous_query.lower()
    for company in company_names:
        topic = re.sub(rf"\b{company.lower()}\b", "", topic, flags=re.IGNORECASE)
    topic = re.sub(
        r"^(please specify|which company)[^:]*", "", topic, flags=re.IGNORECASE
    )
    topic = re.sub(
        r"^(what|who|when|where|why|how|which|does|is|are|can|will|should)\s+",
        "",
        topic.strip(),
    )
    topic = re.sub(r"\s+", " ", topic).strip()

    if not topic:
        topic = "information"
        logging.info(f"No clear topic from '{previous_query}', using 'information'")

    refined_query = f"{topic} for {entity}"
    logging.info(f"Refined query: '{refined_query}'")
    return refined_query


def should_skip_clarification_check(user_input: str) -> bool:
    """
    Returns True if this is a normal question and NOT a clarification attempt.
    """
    text = user_input.strip().lower()

    # 1. Very short input = possible clarification
    if len(text.split()) <= 2:
        return False

    # 2. Starts with common question/command patterns
    patterns = [
        r"^(what|who|when|where|why|how|which|does|is|are|can|will|should)\s+",
        r"\b(salary|cap|maximum|minimum|details|information|about|regarding|meeting|auditor|appointed|appointed by)\b",
        r"\b(for|of|in|at|to|from|with|by)\s+\w+",
        r"\b(show|tell|explain|describe|list|find)\b",
        r"\?$",  # ends with question mark
    ]

    return any(re.search(p, text) for p in patterns)


def detect_folder_style_topic(text: str, files_dict: dict) -> Union[str, None]:
    from fuzzywuzzy import process

    # Normalize input
    user_text = re.sub(r"[^a-zA-Z0-9 /_-]+", " ", text.lower()).strip()

    # Extract folder paths from file list
    all_folders = list(
        set(os.path.dirname(path).lower() for path in files_dict.values())
    )

    # Find best fuzzy match
    match, score = process.extractOne(user_text, all_folders)
    if score >= 70:
        return match
    return None


def get_company_names_from_vector_store() -> list:
    """
    Dynamically fetch company names from vector store documents.
    """
    try:
        # Search for documents containing company-related terms
        docs = vector_store.similarity_search("company names", k=10)
        company_names = set()
        for doc in docs:
            content = doc.page_content.lower()
            # Extract potential company names (simple heuristic, adjust as needed)
            for company in ["gmmco", "gts", "iims", "hbt"]:  # Seed with known names
                if company in content:
                    company_names.add(company)
            # Add regex to extract other potential names (e.g., capitalized words)
            matches = re.findall(
                r"\b[A-Z][a-zA-Z\s&]+(?=\s*(Limited|Ltd|LLP|Inc))\b", content
            )
            company_names.update(matches)
        return list(company_names)
    except Exception as e:
        logging.error(f"Error fetching company names from vector store: {e}")
        # Fallback to minimal set if vector store fails
        return ["gmmco", "gts", "iims", "hbt"]


def is_meta_query(text: str) -> Union[str, None]:
    """
    Detect if the input is a meta query about the bot or its documents.
    Returns the type of meta query ('bot_purpose', 'document_list', None).
    """
    text = text.strip().lower()
    bot_purpose_patterns = [
        r"what\s+(is|are)\s+(this\s+bot|you)\s+(about|do|for|capable\s+of|can\s+do)",
        r"tell\s+me\s+about\s+(this\s+bot|you)",
        r"what\s+can\s+(this\s+bot|you)\s+do",
        r"how\s+does\s+(this\s+bot|you)\s+work",
    ]
    document_list_patterns = [
        r"what\s+(documents?|files?)\s+(do\s+you\s+have|are\s+available|are\s+there)",
        r"list\s+(all\s+)?documents",
        r"show\s+(me\s+)?files",
        r"what\s+(kind|type)\s+of\s+(documents?|files?)\s+do\s+you\s+have",
    ]

    if any(re.search(pattern, text) for pattern in bot_purpose_patterns):
        return "bot_purpose"
    if any(re.search(pattern, text) for pattern in document_list_patterns):
        return "document_list"
    return None


@app.route("/chat", methods=["POST"])
def chat():
    global vector_store
    user_input = request.json.get("message", "")
    if not user_input:
        return jsonify({"error": "Empty message"}), 400

    if not vector_store:
        initialize_vector_store()

    # Clean up old previews
    try:
        if os.path.exists(PREVIEW_FOLDER):
            for root, dirs, files in os.walk(PREVIEW_FOLDER, topdown=False):
                for name in files:
                    file_path = os.path.join(root, name)
                    try:
                        os.remove(file_path)
                    except Exception as e:
                        logging.warning(f"Failed to delete file {file_path}: {str(e)}")
                for name in dirs:
                    dir_path = os.path.join(root, name)
                    try:
                        os.rmdir(dir_path)
                    except Exception as e:
                        logging.warning(
                            f"Failed to delete directory {dir_path}: {str(e)}"
                        )
            logging.info("Cleared old previews from PREVIEW_FOLDER")
    except Exception as e:
        logging.warning(
            f"Failed to clear PREVIEW_FOLDER: {str(e)}. Continuing execution."
        )
    os.makedirs(PREVIEW_FOLDER, exist_ok=True)

    available_files_dict = get_available_files()
    file_action = detect_explicit_file_action(user_input, available_files_dict)

    # Dynamically fetch company names
    company_names = get_company_names_from_vector_store()
    logging.info(f"Dynamically fetched company names: {company_names}")

    chat_history = memory.load_memory_variables({})["chat_history"]
    previous_query = None
    previous_response = None

    if chat_history and len(chat_history) >= 2:
        # Access content directly from HumanMessage and AIMessage
        if isinstance(chat_history[-2], HumanMessage):
            previous_query = chat_history[-2].content
        if isinstance(chat_history[-1], AIMessage):
            previous_response = chat_history[-1].content

    # Store original input for fallback
    original_input = user_input

    # --- New: Handle greetings ---
    greeting_patterns = r"^(hi|hello|hey|greetings)(\s+.*)?$"
    if re.match(greeting_patterns, user_input.lower()):
        answer = (
            "Hey there! I'm here to help you with information from internal business documents for GMMCO, GTS, IIMS, and HBT. "
            "What would you like to know about? For example, you can ask about meetings, financial reports, or specific files."
        )
        memory.save_context({"input": user_input}, {"output": answer})
        return jsonify({"answer": answer, "links": []})

    # --- New: Handle meta queries ---
    meta_query_type = is_meta_query(user_input)
    if meta_query_type == "bot_purpose":
        answer = (
            "I'm a chatbot designed to help you navigate internal business documents for GMMCO, GTS, IIMS, and HBT. "
            "I can answer questions about board meetings, financial summaries, audit reports, and more, using only the provided documents. "
            "You can also ask me to open specific files or list available documents. "
            "What would you like to explore?"
        )
        memory.save_context({"input": user_input}, {"output": answer})
        return jsonify({"answer": answer, "links": []})

    if meta_query_type == "document_list":
        files_dict = get_available_files()
        if not files_dict:
            answer = "No documents are currently available in the system. Try uploading some files or checking back later!"
            memory.save_context({"input": user_input}, {"output": answer})
            return jsonify({"answer": answer, "links": []})

        # Summarize document types and folders
        file_types = set(
            os.path.splitext(fname)[1].lower() for fname in files_dict.keys()
        )
        folders = set(os.path.dirname(path) for path in files_dict.values() if path)
        file_type_summary = ", ".join([ext.lstrip(".") for ext in file_types if ext])
        folder_summary = (
            ", ".join([folder for folder in folders if folder]) or "various folders"
        )

        answer = (
            f"I have access to documents like {file_type_summary} files stored in {folder_summary}. "
            "You can ask for specific files (e.g., 'show me the latest board meeting minutes') or details from them "
            "(e.g., 'what was approved in GMMCO's last meeting?'). Want me to list some specific files or dive into a topic?"
        )
        memory.save_context({"input": user_input}, {"output": answer})
        return jsonify({"answer": answer, "links": []})

    # --- End of new meta query handling ---

    # Check for clarification
    if (
        previous_query
        and is_clarification_input(user_input, previous_query, company_names)
        and not should_skip_clarification_check(user_input)
    ):
        refined_query = handle_clarification(user_input, previous_query, company_names)
        if refined_query:
            logging.info(f"Clarification refined into query: {refined_query}")
            user_input = refined_query
        else:
            # Fallback clarification
            entity = user_input.strip("?. ").lower()
            topic = re.sub(
                r"\b(" + "|".join(company_names) + r")\b",
                "",
                previous_query,
                flags=re.IGNORECASE,
            )
            topic = re.sub(r"[^\w\s]", "", topic)
            topic = re.sub(r"\s+", " ", topic).strip()

            if topic and entity:
                fallback_query = f"{topic} for {entity}"
                logging.info(f"Fallback clarification rephrased: '{fallback_query}'")
                user_input = fallback_query
            else:
                logging.info(f"Could not process '{user_input}'")
                memory.save_context(
                    {"input": user_input},
                    {
                        "output": f"Sorry, I couldn't find details for '{user_input}'. Try adding more details or a company name (e.g., GMMCO, GTS)."
                    },
                )
                return (
                    jsonify(
                        {
                            "answer": f"Sorry, I couldn't find details for '{user_input}'. Try adding more details or a company name (e.g., GMMCO, GTS).",
                            "links": [],
                        }
                    ),
                    200,
                )

    # Handle repeated company name or vague input after refinement
    vague_pattern = (
        r"^(this|that|more|details|it|further|info|information|about|regarding|same)$"
    )
    if (
        (
            user_input.lower() in [company.lower() for company in company_names]
            or re.match(vague_pattern, user_input.lower())
        )
        and previous_query
        and " for " in previous_query.lower()
    ):
        logging.info(
            f"Repeated company name or vague input '{user_input}' after refined query, prompting for details"
        )
        answer = f"Please provide more details about what you want to know for {user_input} (e.g., meeting details, financial performance)."
        memory.save_context({"input": user_input}, {"output": answer})
        return (
            jsonify(
                {
                    "answer": answer,
                    "links": [],
                }
            ),
            200,
        )

    # Check for modification intent
    modification_keywords = r"\b(update|change|modify|revise|edit)\b"
    is_modification_request = bool(re.search(modification_keywords, user_input.lower()))

    # Handle queries like "what are the files related to <topic>"
    def is_file_lookup_query(text: str) -> bool:
        lowered = text.strip().lower()
        return bool(
            re.match(
                r"^(what\s+are\s+(the\s+)?)?(files?|documents?)\s+(related\s+to|under|from|about|for)\s+",
                lowered,
            )
        )

    # Only attempt folder-style lookup for file-listing intent
    if is_file_lookup_query(user_input):
        folder_match = detect_folder_style_topic(user_input, available_files_dict)
        if folder_match:
            matching_files = [
                (fname, path)
                for fname, path in available_files_dict.items()
                if folder_match in path.lower()
            ]
            if matching_files:
                response_lines = [
                    f"<li><strong>{i+1}.</strong> 📎 <code>{fname}</code><br>📁 <code>{path}</code></li>"
                    for i, (fname, path) in enumerate(matching_files)
                ]
                memory.save_context(
                    {"input": user_input},
                    {
                        "output": f"Files under folder matching {folder_match}: {''.join(response_lines)}"
                    },
                )
                return jsonify(
                    {
                        "answer": f"<p>Files under folder matching <strong>{folder_match}</strong>:</p><ul>{''.join(response_lines)}</ul>",
                        "links": [],
                    }
                )
            else:
                logging.info(f"No files matched folder path: {folder_match}")
                memory.save_context(
                    {"input": user_input},
                    {"output": f"No files found under folder path {folder_match}."},
                )
                return jsonify(
                    {
                        "answer": f"<p>No files found under folder path <strong>{folder_match}</strong>.</p>",
                        "links": [],
                    }
                )

    if is_file_lookup_query(user_input):
        logging.info("Detected document-listing type query.")
        topic = re.sub(
            r"(what|are|the|available|files|documents|related|to|about|regarding|under|in|of|for|from)",
            "",
            user_input.lower(),
        )
        topic = re.sub(r"[^a-zA-Z0-9 ]+", " ", topic).strip()
        logging.info(f"Normalized topic for matching: '{topic}'")

        available_files = get_available_files()
        folder_matches = [
            (fname, path)
            for fname, path in available_files.items()
            if topic in path.lower()
        ]

        if folder_matches:
            logging.info(
                f"{len(folder_matches)} path-based matches found for topic '{topic}'."
            )
            response_lines = [
                f"<li><strong>{i+1}.</strong> 📎 <code>{fname}</code><br>📁 <code>{path}</code></li>"
                for i, (fname, path) in enumerate(folder_matches)
            ]
            memory.save_context(
                {"input": user_input},
                {
                    "output": f"Files found under folders matching {topic}: {''.join(response_lines)}"
                },
            )
            return jsonify(
                {
                    "answer": f"<p>Here are the files found under folders matching <strong>{topic}</strong>:</p><ul>{''.join(response_lines)}</ul>",
                    "links": [],
                }
            )

        matches = []
        for fname, path in available_files.items():
            normalized = re.sub(r"[^a-zA-Z0-9 ]+", " ", fname.lower())
            score = fuzz.partial_ratio(topic, normalized)
            if score > 60:
                matches.append((fname, path, score))
                logging.debug(f"Matched file: '{fname}' with score {score}")

        matches.sort(key=lambda x: x[2], reverse=True)

        if matches:
            logging.info(
                f"{len(matches)} fuzzy filename matches found for topic '{topic}'."
            )
            response_lines = [
                f"<li><strong>{i+1}.</strong> 📎 <code>{fname}</code><br>📁 <code>{path}</code></li>"
                for i, (fname, path, _) in enumerate(matches)
            ]
            memory.save_context(
                {"input": user_input},
                {"output": f"Files related to {topic}: {''.join(response_lines)}"},
            )
            return jsonify(
                {
                    "answer": f"<p>The available files related to <strong>{topic}</strong> are:</p><ul>{''.join(response_lines)}</ul>",
                    "links": [],
                }
            )

        logging.info(f"No matches found for topic '{topic}'.")
        memory.save_context(
            {"input": user_input}, {"output": f"No files were found matching {topic}."}
        )
        return jsonify(
            {
                "answer": f"<p>No files were found matching <strong>{topic}</strong>.</p>",
                "links": [],
            }
        )

    # Handle file actions
    if file_action:
        guessed_filename, full_path = file_action
        logging.info(f"Searching for file with '{user_input}'")
        available_files_dict = get_available_files()
        if available_files_dict:
            match = custom_guess_filename(user_input, available_files_dict)
            if (
                isinstance(match, tuple)
                and len(match) == 2
                and isinstance(match[1], list)
            ):
                best_match, close_matches = match
                guessed_filename, full_path = best_match
                options = [f"{fname} ({path})" for fname, path in close_matches]
                memory.save_context(
                    {"input": user_input},
                    {
                        "output": f"Multiple files match your query. Did you mean: {guessed_filename} ({full_path}) or one of these: {', '.join(options)}?"
                    },
                )
                return jsonify(
                    {
                        "answer": f"Multiple files match your query. Did you mean: {guessed_filename} ({full_path}) or one of these: {', '.join(options)}?",
                        "links": [],
                    }
                )
            elif match:
                guessed_filename, full_path = match
            else:
                match = process.extractOne(
                    user_input,
                    available_files_dict.keys(),
                    scorer=fuzz.token_sort_ratio,
                )
                if match and match[1] > 50:
                    guessed_filename = match[0]
                    full_path = available_files_dict[guessed_filename]
                    logging.info(
                        f"Fallback match: {guessed_filename} ({full_path}) with score {match[1]}"
                    )
        else:
            logging.warning("No files available from SharePoint for matching.")
            memory.save_context(
                {"input": user_input},
                {"output": "No files found in SharePoint to match your query."},
            )
            return (
                jsonify({"error": "No files found in SharePoint to match your query."}),
                404,
            )

        download_url, web_url = find_file_in_sharepoint(
            guessed_filename, path=full_path
        )
        if not download_url or not web_url:
            logging.error(
                f"File not found in SharePoint: {guessed_filename} (Path: {full_path})"
            )
            memory.save_context(
                {"input": user_input}, {"output": f"File not found: {guessed_filename}"}
            )
            return jsonify({"error": f"File not found: {guessed_filename}"}), 404

        preview_file = generate_local_preview(download_url, guessed_filename)
        if not preview_file:
            logging.error(f"Failed to generate preview for {guessed_filename}")
            memory.save_context(
                {"input": user_input},
                {"output": f"Failed to generate preview for {guessed_filename}"},
            )
            return (
                jsonify(
                    {"error": f"Failed to generate preview for {guessed_filename}"}
                ),
                500,
            )

        embed_url = url_for("serve_preview", filename=preview_file)
        file_links = [
            {
                "url": embed_url,
                "embed_url": embed_url,
                "name": guessed_filename,
                "preview": True,
                "open_inline": True,
            }
        ]
        memory.save_context(
            {"input": user_input}, {"output": f"Opening file: {guessed_filename}"}
        )
        return jsonify(
            {"answer": f"Opening file: {guessed_filename}", "links": file_links}
        )

    # Handle modification request
    if is_modification_request and file_action:
        guessed_filename, full_path = file_action
        download_url, web_url = find_file_in_sharepoint(
            guessed_filename, path=full_path
        )
        if not download_url:
            logging.error(
                f"File not found in SharePoint: {guessed_filename} (Path: {full_path})"
            )
            memory.save_context(
                {"input": user_input},
                {"output": f"File not found in SharePoint: {guessed_filename}"},
            )
            return (
                jsonify({"error": f"File not found in SharePoint: {guessed_filename}"}),
                404,
            )

        temp_input_path = os.path.join("input_docs", guessed_filename)
        os.makedirs("input_docs", exist_ok=True)
        response = requests.get(download_url)
        response.raise_for_status()
        with open(temp_input_path, "wb") as f:
            f.write(response.content)

        timestamp = str(int(time.time()))
        temp_filename = f"{timestamp}_{guessed_filename}"
        temp_input_path_with_timestamp = os.path.join("input_docs", temp_filename)
        os.rename(temp_input_path, temp_input_path_with_timestamp)

        try:
            file_processor.process_file(temp_input_path_with_timestamp)
            logging.info(f"Processed file: {temp_input_path_with_timestamp}")

            processed_file_path = os.path.join("output_docs", temp_filename)
            final_output_path = os.path.join("output_docs", guessed_filename)
            if os.path.exists(processed_file_path):
                shutil.move(processed_file_path, final_output_path)
            else:
                logging.warning(
                    f"Processed file not found at: {processed_file_path}. Applying default modification."
                )
                if guessed_filename.lower().endswith(".txt"):
                    with open(
                        temp_input_path_with_timestamp, "a", encoding="utf-8"
                    ) as f:
                        f.write(
                            f"\n\n[Updated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
                        )
                    shutil.copy2(temp_input_path_with_timestamp, final_output_path)
                elif guessed_filename.lower().endswith(".docx"):
                    doc = DocxReader(temp_input_path_with_timestamp)
                    doc.add_paragraph(
                        f"[Updated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
                    )
                    doc.save(final_output_path)
                elif guessed_filename.lower().endswith(".xlsx"):
                    df = pd.read_excel(temp_input_path_with_timestamp)
                    new_row = pd.DataFrame(
                        [
                            [
                                f"Updated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
                            ]
                            + [""] * (len(df.columns) - 1)
                        ],
                        columns=df.columns,
                    )
                    df = pd.concat([df, new_row], ignore_index=True)
                    df.to_excel(final_output_path, index=False)

            token = get_access_token()
            site_id = get_site_id()
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/octet-stream",
            }
            upload_url = f"https://graph.microsoft.com/v1.0/sites/{site_id}/drive/root:/{full_path}:/content"
            with open(final_output_path, "rb") as f:
                response = requests.put(upload_url, headers=headers, data=f)
            if response.status_code >= 300:
                raise Exception(f"SharePoint upload failed: {response.text}")
            logging.info(f"Uploaded updated file to SharePoint: {upload_url}")

            os.remove(temp_input_path_with_timestamp)
            os.remove(final_output_path)
            logging.info(
                f"Cleaned up temporary files: {temp_input_path_with_timestamp}, {final_output_path}"
            )

            initialize_vector_store()
            logging.info("Vector store reinitialized with updated documents")

            _, web_url = find_file_in_sharepoint(guessed_filename, path=full_path)
            embed_url = (
                web_url + "?web=1"
                if web_url and "error" not in web_url.lower()
                else f"https://view.officeapps.live.com/op/embed.aspx?src={urllib.parse.quote(download_url)}"
            )
            file_links = [
                {
                    "url": embed_url,
                    "embed_url": embed_url,
                    "name": guessed_filename,
                    "preview": True,
                    "open_inline": True,
                }
            ]
            memory.save_context(
                {"input": user_input}, {"output": f"File updated: {guessed_filename}"}
            )
            return jsonify(
                {"answer": f"File updated: {guessed_filename}", "links": file_links}
            )
        except Exception as e:
            logging.error(f"Failed to process file: {str(e)}")
            if os.path.exists(temp_input_path_with_timestamp):
                os.remove(temp_input_path_with_timestamp)
            memory.save_context(
                {"input": user_input}, {"output": f"Failed to process file: {str(e)}"}
            )
            return jsonify({"error": f"Failed to process file: {str(e)}"}), 500

    # Process query with QA chain
    try:
        input_tokens = estimate_tokens(user_input)
        logging.info(f"Input tokens: {input_tokens}")

        # Build a richer prompt including chat history
        history_context = ""
        if chat_history:
            # Handle HumanMessage and AIMessage objects
            history_pairs = []
            for i in range(0, len(chat_history), 2):
                user_msg = (
                    chat_history[i].content
                    if i < len(chat_history)
                    and isinstance(chat_history[i], HumanMessage)
                    else ""
                )
                ai_msg = (
                    chat_history[i + 1].content
                    if i + 1 < len(chat_history)
                    and isinstance(chat_history[i + 1], AIMessage)
                    else ""
                )
                if user_msg and ai_msg:
                    history_pairs.append(f"User: {user_msg}\nAssistant: {ai_msg}")
            if history_pairs:
                history_context = (
                    "Previous conversation:\n"
                    + f"{''.join(history_pairs[-2:])}"
                    + "\n\n"
                )

        combined_query = f"{history_context}Current question: {user_input}\nNote: If the input refers to an entity (e.g., a person or LEI) that may appear across multiple companies, extract and show all distinct mentions from the document for each matching company or role, even if not explicitly requested. Prioritize the most recent information per company."
        qa_chain = get_qa_chain()
        result = qa_chain.invoke(
            {
                "input": combined_query,
                "chat_history": chat_history,
            }
        )

        # Extract answer
        answer = convert_markdown_to_html(result["answer"].strip())

        # Summarize if too long
        if estimate_tokens(answer) > 200:
            summary_prompt = f"Summarize the following response to 200 tokens or fewer, including only the most recent information relevant to {user_input}, using exact details from the latest document section (e.g., names, dates, conditions) without including details from older sections: {answer}"
            summary_result = llm_chain.invoke(
                {"input": summary_prompt, "chat_history": chat_history, "context": ""}
            )
            answer = convert_markdown_to_html(summary_result.strip())
            logging.info(f"Summarized answer to reduce tokens: {answer}")

        # Prevent looping clarification prompts
        if "please specify" in answer.lower() and user_input.lower() in [
            company.lower() for company in company_names
        ]:
            logging.info(
                f"Response is a clarification prompt for company '{user_input}', rewriting to avoid loop"
            )
            answer = f"Please provide more details about what you want to know for {user_input} (e.g., meeting details, financial performance)."
            memory.save_context({"input": user_input}, {"output": answer})
        else:
            memory.save_context({"input": user_input}, {"output": answer})

        logging.info(f"Generated answer: {answer}")
        answer_tokens = estimate_tokens(answer)
        logging.info(f"Estimated total tokens: {input_tokens + answer_tokens}")

        return jsonify({"answer": answer, "links": []})
    except Exception as e:
        logging.error(f"QA chain error: {str(e)}")
        memory.save_context(
            {"input": user_input}, {"output": f"Failed to process query: {str(e)}"}
        )
        return jsonify({"error": f"Failed to process query: {str(e)}"}), 500


@app.route("/output_files/<filename>")
def download_output_file(filename):
    file_path = os.path.join("output_docs", filename)
    if os.path.exists(file_path):
        if filename.lower().endswith((".html", ".aspx")):
            return send_file(file_path, mimetype="text/html")
        return send_file(file_path, as_attachment=False)
    else:
        logging.error(f"Output file not found: {filename}")
        return jsonify({"error": f"File not found: {filename}"}), 404


@app.route("/")
def index():
    return "Flask API running. Use POST /chat"


@app.route("/health", methods=["GET"])
def health_check():
    return "OK", 200


# WSGI entry point for gunicorn/App Service
application = app


# For local development only
if __name__ == "__main__":
    logging.info("Flask app running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000)
