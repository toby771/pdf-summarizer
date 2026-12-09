import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA
from langchain_core.language_models.llms import LLM
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransformersSeq2SeqLLM(LLM):
    model: Any
    tokenizer: Any
    max_new_tokens: int = 512

    @property
    def _llm_type(self) -> str:
        return "transformers_seq2seq"

    def _call(self, prompt: str, stop: list[str] | None = None, **kwargs: Any) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {name: tensor.to(self.model.device) for name, tensor in inputs.items()}
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens)

        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        if stop:
            stop_positions = [answer.find(marker) for marker in stop if marker in answer]
            if stop_positions:
                answer = answer[:min(stop_positions)]
        return answer


class LocalRAGSystem:
    def __init__(self):
        self.documents = []
        self.vector_store = None
        self.embeddings = None
        self.llm = None
        self.qa_chain = None

    def find_pdfs(self, pdf_paths=None):
        pdf_paths = pdf_paths or sorted(Path.cwd().glob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(
                f"No PDF files found. Pass PDF paths as arguments or place PDFs in {Path.cwd()}."
            )

        for pdf_path in pdf_paths:
            if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(f"Using PDFs: {pdf_paths}")
        return [str(pdf_path) for pdf_path in pdf_paths]


    def load_documents(self, pdf_paths):
        for pdf_path in pdf_paths:
            loader = PyPDFLoader(pdf_path)
            documents = loader.load()
            self.documents.extend(documents)

        logger.info(f"Loaded {len(self.documents)} pages in total.")

    def split_documents(self, chunk_size=2000, chunk_overlap=200):
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.document_chunks = text_splitter.split_documents(self.documents)
        logger.info(f"Split into {len(self.document_chunks)} chunks.")

    def setup_embeddings(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        logger.info(f"Embedding model {model_name} loaded.")

    def create_vector_store(self):
        self.vector_store = FAISS.from_documents(self.document_chunks, self.embeddings)
        logger.info("Created the FAISS vector store.")

    def setup_local_llm(self, model_id="google/flan-t5-base", device="auto"):
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, device_map=device)
        self.llm = TransformersSeq2SeqLLM(model=model, tokenizer=tokenizer)
        logger.info(f"Local LLM {model_id} ready.")

    def setup_qa_chain(self, k=3):
        self.qa_chain = RetrievalQA.from_chain_type(
            llm = self.llm,
            chain_type="stuff",
            retriever=self.vector_store.as_retriever(search_kwargs={"k": k}) 
        )

        logger.info(f"RetrievalQA chain set with top {k} documents retrieved.")

    def answer_question(self, question):
        answer = self.qa_chain.run(question)
        logger.info(f"Answered question: {question}")
        return answer

    def run_setup(self, chunk_size=1000, chunk_overlap=200, model_id="google/flan-t5-base", k=3, pdf_paths=None):
        pdf_paths = self.find_pdfs(pdf_paths)
        self.load_documents(pdf_paths)
        self.split_documents(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.setup_embeddings()
        self.create_vector_store()
        self.setup_local_llm(model_id=model_id)
        self.setup_qa_chain(k=k)

        logger.info("RAG summarizer is ready to answer questions.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Answer questions about local PDF documents.")
    parser.add_argument(
        "pdfs",
        nargs="*",
        type=Path,
        help="PDF files to process (defaults to PDFs in the current directory)",
    )
    args = parser.parse_args()

    rag = LocalRAGSystem()
    rag.run_setup(pdf_paths=args.pdfs)

    q1 = "What is the main topic of the documents?"
    print(f"Q: {q1}\n: {rag.answer_question(q1)}")

    q2 = "Summarize the key points from the documents."
    print(f"Q: {q2}\n: {rag.answer_question(q2)}")

