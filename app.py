import os
import gradio as gr

from transformers import pipeline

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_pinecone import PineconeVectorStore

from pinecone import Pinecone

# =====================================================
# PINECONE CONFIG
# =====================================================

PINECONE_API_KEY = "pcsk_3BBCcw_Au76xHTBiufXYWQRZgWh6XyAse6k3hdMPvjcdQGLbKyGX8HpmLJHTLNhc4jevpf"
INDEX_NAME = "face"

# =====================================================
# SET ENV VARIABLE
# =====================================================

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY

# =====================================================
# CONNECT TO PINECONE
# =====================================================

pc = Pinecone(api_key=PINECONE_API_KEY)

# =====================================================
# LOAD HUGGING FACE MODEL
# =====================================================

llm = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================================
# PROCESS PDF
# =====================================================

def process_pdf(pdf_file):

    if pdf_file is None:
        return "Please upload a PDF."

    # Load PDF
    loader = PyPDFLoader(pdf_file.name)
    documents = loader.load()

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    docs = text_splitter.split_documents(documents)

    # Store chunks in Pinecone
    PineconeVectorStore.from_documents(
        documents=docs,
        embedding=embeddings,
        index_name=INDEX_NAME,
        pinecone_api_key=PINECONE_API_KEY
    )

    return f"PDF processed successfully! Total chunks: {len(docs)}"


# =====================================================
# QUESTION ANSWERING
# =====================================================

def ask_question(question):

    if not question:
        return "Please enter a question."

    # Connect to existing Pinecone index
    vector_store = PineconeVectorStore(
        index_name=INDEX_NAME,
        embedding=embeddings,
        pinecone_api_key=PINECONE_API_KEY
    )

    # Similarity search
    results = vector_store.similarity_search(
        question,
        k=3
    )

    # Build context
    context = ""

    for result in results:
        context += result.page_content + "\n"

    # Prompt
    prompt = f"""
    Answer the question using the context below.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Generate answer
    response = llm(
        prompt,
        max_new_tokens=200
    )

    return response[0]["generated_text"]

# =====================================================
# GRADIO UI
# =====================================================

with gr.Blocks() as demo:

    gr.Markdown("# AI Chatbot using Hugging Face + Pinecone")

    with gr.Tab("Upload PDF"):

        pdf_input = gr.File(
            label="Upload PDF",
            file_types=[".pdf"]
        )

        upload_output = gr.Textbox(
            label="Upload Status"
        )

        upload_button = gr.Button("Process PDF")

        upload_button.click(
            fn=process_pdf,
            inputs=pdf_input,
            outputs=upload_output
        )

    with gr.Tab("Ask Questions"):

        question_input = gr.Textbox(
            label="Ask Question"
        )

        answer_output = gr.Textbox(
            label="AI Answer",
            lines=10
        )

        ask_button = gr.Button("Get Answer")

        ask_button.click(
            fn=ask_question,
            inputs=question_input,
            outputs=answer_output
        )

# =====================================================
# RUN APPLICATION
# =====================================================

demo.launch()