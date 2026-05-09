# PDF RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit that lets you upload PDF documents and ask questions about their content. It uses OpenAI's GPT models for generating answers and local HuggingFace embeddings for document retrieval.

## How It Works

1. **Upload a PDF** — The app extracts text from all pages using `pdfplumber`.
2. **Text chunking** — The extracted text is split into overlapping chunks (1000 chars, 200 overlap) for better retrieval.
3. **Embedding & indexing** — Chunks are embedded locally using the `sentence-transformers/all-MiniLM-L6-v2` model and stored in a FAISS vector index.
4. **Question answering** — When you ask a question, the app retrieves the 4 most relevant chunks (MMR search) and sends them as context to OpenAI's GPT model, which generates an answer grounded in the document.

## Tech Stack

| Component | Library |
|-----------|---------|
| UI | Streamlit |
| PDF parsing | pdfplumber |
| LLM | HuggingFace Inference API (Mistral-7B-Instruct) |
| Embeddings | HuggingFace sentence-transformers (local) |
| Vector store | FAISS (in-memory) |
| Orchestration | LangChain (LCEL chains) |

## Prerequisites

- Python 3.10+
- A HuggingFace API token (free — get one at https://huggingface.co/settings/tokens)

## Installation

1. **Clone or navigate to the project directory:**

   ```bash
   cd ~/PycharmProjects/PythonProject
   ```

2. **Create and activate a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate        # macOS/Linux
   # venv\Scripts\activate         # Windows
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Create a `.env` file** in the project root:

   ```env
   HUGGINGFACEHUB_API_TOKEN=hf_your-token-here
   HF_MODEL=mistralai/Mistral-7B-Instruct-v0.3
   ```

   | Variable | Required | Default | Description |
   |----------|----------|---------|-------------|
   | `HUGGINGFACEHUB_API_TOKEN` | Yes | — | Your HuggingFace API token (free tier works) |
   | `HF_MODEL` | No | `mistralai/Mistral-7B-Instruct-v0.3` | Any text-generation model on HuggingFace Hub |

## Running the App

```bash
streamlit run ragchatbot.py
```

The app will open in your browser at `http://localhost:8501`.

## Usage

1. Open the app in your browser.
2. Use the sidebar to upload a PDF file.
3. Wait for the embedding model to load (first run downloads ~90MB).
4. Type your question in the text input field.
5. The chatbot will retrieve relevant sections from your PDF and generate an answer.

## Project Structure

```
PythonProject/
├── ragchatbot.py        # Main application
├── requirements.txt     # Python dependencies
├── .env                 # Environment variables (create this — not committed)
└── README.md            # This file
```

## Configuration

### Changing the Model

Set `HF_MODEL` in your `.env` to any text-generation model on HuggingFace Hub:

- `mistralai/Mistral-7B-Instruct-v0.3` — Good quality, fast (default)
- `meta-llama/Meta-Llama-3-8B-Instruct` — Strong instruction following
- `google/gemma-2-9b-it` — Google's compact model
- `HuggingFaceH4/zephyr-7b-beta` — Fine-tuned for chat

### Tuning Retrieval

In `ragchatbot.py`, you can adjust:

- `chunk_size` / `chunk_overlap` in the text splitter for different document types
- `search_kwargs={"k": 4}` to retrieve more or fewer chunks
- `temperature=0.3` on the LLM for more/less creative answers

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `HUGGINGFACEHUB_API_TOKEN is not set` | Create a `.env` file with your token or export it: `export HUGGINGFACEHUB_API_TOKEN=hf_...` |
| `No readable text found in this PDF` | The PDF may be image-based (scanned). This app only supports text-based PDFs. |
| `HuggingFace API error: 401` | Your token is invalid or expired. Check at https://huggingface.co/settings/tokens |
| `HuggingFace API error: 503` | The model is loading (cold start). Wait 20-60 seconds and try again. |
| `HuggingFace API error: 429` | Rate limited on free tier. Wait a moment and retry. |
| Slow first run | The embedding model (~90MB) downloads on first use. Subsequent runs use the cached model. |
