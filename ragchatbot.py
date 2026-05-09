import os

import pdfplumber
import streamlit as st
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from langchain_core.language_models.llms import LLM
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load .env values once at startup.
load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_MODEL = os.getenv("HF_MODEL", "openai/gpt-oss-120b")


class HuggingFaceLLM(LLM):
    model: str = ""
    token: str = ""
    temperature: float = 0.3
    max_tokens: int = 1000

    @property
    def _llm_type(self) -> str:
        return "huggingface_inference"

    def _call(self, prompt: str, **kwargs) -> str:
        client = InferenceClient(token=self.token)
        response = client.chat_completion(
            messages=[{"role": "user", "content": prompt}],
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content

st.header("My First Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type="pdf")


if file is not None:
    if not HF_TOKEN:
        st.error("HF_TOKEN is not set. Add it to your .env file or environment variables.")
        st.stop()

    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"

    if not text.strip():
        st.warning("No readable text found in this PDF.")
        st.stop()

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ""],
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = text_splitter.split_text(text)

    # Local embeddings — runs on your machine, no API calls needed.
    with st.spinner("Loading embedding model (first run downloads ~90MB)..."):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

    try:
        vector_store = FAISS.from_texts(chunks, embeddings)
    except Exception as exc:
        st.error(f"Error building vector store: {exc}")
        st.stop()

    user_question = st.text_input("Type your question here")

    def format_docs(docs):
        return "\n\n".join([doc.page_content for doc in docs])

    doc_retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 4})

    llm = HuggingFaceLLM(
        model=HF_MODEL,
        token=HF_TOKEN,
        temperature=0.3,
        max_tokens=1000,
    )

    # provide the prompts
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant answering questions about a PDF document.\n\n"
         "Guidelines:\n"
         "1. Provide complete, well-explained answers using the context below.\n"
         "2. Include relevant details, numbers, and explanation, include it to give a thorough response.\n"
         "3. If the context mentions related information, include it to give fuller picture.\n"
         "4. Only use information from the provided context - do not use outside knowledge.\n"
         "5. Summarize long information, ideally in bullets where needed\n"
         "6. If the information is not in the context, say so politely.\n\n"
         "Context:\n{context}"),
        ("human", "{question}")
    ])

    chain = (
        {"context": doc_retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    if user_question:
        try:
            with st.spinner("Thinking..."):
                response = chain.invoke(user_question)
            st.write(response)
        except Exception as exc:
            st.error(f"HuggingFace API error: {exc}")
