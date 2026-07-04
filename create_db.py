import os
import shutil
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import GPT4AllEmbeddings
from langchain_chroma import Chroma
from PyPDF2 import PdfReader

CHROMA_PATH = "chroma"

gpt4all_embeddings = GPT4AllEmbeddings(
    model_name="all-MiniLM-L6-v2.gguf2.f16.gguf",
    gpt4all_kwargs={'allow_download': True}
)

def process_uploaded_files(uploaded_files):
    """Process PDFs uploaded from Streamlit and update Chroma DB."""
    documents = []
    for uploaded_file in uploaded_files:
        pdf_reader = PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        documents.append(Document(page_content=text, metadata={"source": uploaded_file.name}))
    
    if not documents:
        print("No PDF content found.")
        return
    
    chunks = split_text(documents)
    save_to_chroma(chunks)

def split_text(documents: list[Document]):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=100,
        length_function=len,
        add_start_index=True,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks

def save_to_chroma(chunks: list[Document]):
    """Save chunks into Chroma DB, handling Windows file locks safely."""
    # إعادة تسمية المجلد القديم إذا موجود
    if os.path.exists(CHROMA_PATH):
        backup_path = CHROMA_PATH + "_backup"
        try:
            os.rename(CHROMA_PATH, backup_path)
            print(f"Renamed existing Chroma folder to {backup_path}")
        except PermissionError:
            print("Could not rename existing Chroma folder, some files may be in use.")
    
    db = Chroma.from_documents(
        chunks, gpt4all_embeddings, persist_directory=CHROMA_PATH
    )
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")
