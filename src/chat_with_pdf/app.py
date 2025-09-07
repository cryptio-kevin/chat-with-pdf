from __future__ import annotations

import os
from typing import List, Optional

import gradio as gr
from dotenv import load_dotenv

# Reduce noisy telemetry from Chroma/PostHog in development BEFORE importing chroma
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("POSTHOG_DISABLED", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from chromadb.config import Settings as ChromaSettings
import logging

# Silence chatty loggers
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("posthog").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
logging.getLogger("tokenizers").setLevel(logging.ERROR)

load_dotenv()

def build_vectorstore_from_pdfs(
    pdf_paths: List[str],
    persist_directory: Optional[str] = None,
) -> Chroma:
    """Load PDFs with Unstructured, then build a Chroma vectorstore with HF embeddings.

    The Unstructured loader produces paragraph-level `Document` chunks, which we index
    directly without additional splitting.
    """
    all_documents = []
    for pdf_path in pdf_paths:
        loader = UnstructuredPDFLoader(pdf_path, strategy="fast", languages=["eng"])
        documents = loader.load()
        all_documents.extend(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    client_settings = ChromaSettings(anonymized_telemetry=False)

    vectorstore = Chroma.from_documents(
        documents=all_documents,
        embedding=embeddings,
        persist_directory=persist_directory,
        client_settings=client_settings,
    )

    return vectorstore


def create_conversational_chain(vectorstore: Chroma, model: str = "gpt-4o-mini"):
    """Create a ConversationalRetrievalChain backed by OpenAI chat model."""
    llm = ChatOpenAI(model=model, temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=False,
    )
    return chain


def _index_pdfs(files: list[gr.File]) -> tuple[Chroma | None, object | None, list[dict[str, str]]]:
    """Event handler to index uploaded PDFs and initialize the chain.

    Returns vectorstore, chain, and an initial chatbot history message.
    """
    if not files:
        return None, None, [{"role": "assistant", "content": "Please upload at least one PDF."}]

    pdf_paths = [f.name for f in files]

    persist_dir = os.environ.get("CHROMA_PERSIST_DIR", "./.chroma")
    os.makedirs(persist_dir, exist_ok=True)

    vectorstore = build_vectorstore_from_pdfs(pdf_paths, persist_directory=persist_dir)
    chain = create_conversational_chain(vectorstore)

    return (
        vectorstore,
        chain,
        [
            {
                "role": "assistant",
                "content": f"Indexed {len(pdf_paths)} file(s). Ask a question about them.",
            }
        ],
    )


def _chat(
    message: str,
    chat_history: list[dict],
    chain: object | None,
) -> list[dict[str, str]]:
    """Chat handler that queries the conversational retrieval chain."""
    if chain is None:
        chat_history = chat_history + [
            {"role": "user", "content": message},
            {
                "role": "assistant",
                "content": "Please upload and index PDFs first (click 'Index PDFs').",
            },
        ]
        return chat_history

    def _to_tuples(messages: list[dict]) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        pending_user: Optional[str] = None
        for m in messages:
            role = m.get("role")
            content = m.get("content", "")
            if role == "user":
                pending_user = content
            elif role == "assistant" and pending_user is not None:
                pairs.append((pending_user, content))
                pending_user = None
        return pairs

    history_tuples = _to_tuples(chat_history)
    result = chain.invoke({"question": message, "chat_history": history_tuples})
    answer = result.get("answer", "")
    chat_history = chat_history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return chat_history


def _startup_warning() -> str:
    if not os.environ.get("OPENAI_API_KEY"):
        return (
            "OPENAI_API_KEY is not set. Add it to a .env file (OPENAI_API_KEY=sk-...) "
            "or export it in your shell."
        )
    return ""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Chat with PDF(s)") as demo:
        gr.Markdown("""
        ### Chat with PDF(s)
        - Upload one or more PDF files
        - Click "Index PDFs" to embed and index content in Chroma
        - Ask questions and chat with the documents
        """)

        gr.Markdown(_startup_warning())

        with gr.Row():
            file_uploader = gr.File(
                label="Upload PDF(s)", file_count="multiple", file_types=[".pdf"]
            )
            index_button = gr.Button("Index PDFs")

        chatbot = gr.Chatbot(height=420, type="messages")
        message = gr.Textbox(label="Your question", placeholder="Ask about the PDFs...")
        send_button = gr.Button("Send")
        gr.ClearButton([message, chatbot])

        # App state
        state_vectorstore = gr.State()
        state_chain = gr.State()

        index_button.click(
            fn=_index_pdfs,
            inputs=[file_uploader],
            outputs=[state_vectorstore, state_chain, chatbot],
        )

        send_button.click(
            fn=_chat,
            inputs=[message, chatbot, state_chain],
            outputs=[chatbot],
        )
        message.submit(
            fn=_chat, inputs=[message, chatbot, state_chain], outputs=[chatbot]
        )

    return demo


def main() -> None:
    ui = build_ui()
    ui.launch()


if __name__ == "__main__":
    main()


