# chat-with-pdf

Minimal Poetry template for a chat-with-PDF app.

## Commands
poetry install
poetry run ruff check .
poetry run python -c 'import langchain; import gradio; import unstructured; import sentence_transformers; print("OK")'

## Run the app

1. Install dependencies with Poetry:

   ```bash
   cd /Users/kevin/Documents/Projects/chat-with-pdf
   poetry install
   ```

2. Create a .env file with your OpenAI API key:

   ```bash
   cat > .env << 'EOF'
   OPENAI_API_KEY=sk-...   # your key
   # Optional persistence directory for Chroma
   CHROMA_PERSIST_DIR=./.chroma
   EOF
   ```

3. (Alternative) Export variables in your shell instead of .env:

   ```bash
   export OPENAI_API_KEY=sk-...
   export CHROMA_PERSIST_DIR=./.chroma
   ```

4. Run the app:

   ```bash
   poetry run chat-with-pdf
   ```

   Or:

   ```bash
   poetry run python -m chat_with_pdf
   ```

5. In the UI:

   - Upload one or more PDF files
   - Click "Index PDFs"
   - Ask questions in the chat box

Notes:

- This app uses `UnstructuredPDFLoader` for paragraph-level parsing.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`.
- Vector DB: Chroma. Data can persist if `CHROMA_PERSIST_DIR` is set.
