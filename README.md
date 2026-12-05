# What Would Lee Kuan Yew Do? — RAG Chatbot

An AI chatbot inspired by Lee Kuan Yew's historical speeches and
statements. This is an AI simulation, not Lee Kuan Yew himself.

## Architecture

1. Source documents are listed in a JSON manifest.
2. The ingestion script extracts and splits local documents.
3. Chroma stores document chunks and source metadata.
4. A user question retrieves relevant chunks.
5. Gemini generates an answer using the retrieved context.
6. The interface displays the answer and retrieved sources.

## Technologies

- Python
- Streamlit
- Chroma
- Google Gemini API
- Local Chroma embedding model
- pypdf and BeautifulSoup for document extraction

## Repository structure

- `src/ingest_lky.py`: document ingestion.
- `src/rag_lky.py`: retrieval and Gemini generation.
- `src/test_retrieval_demo.py`: retrieval test.
- `ui/app_lky.py`: Streamlit interface.
- `data/lky_source_manifest.json`: source metadata.
- `eval/lky_cases.json`: evaluation questions.
- `eval/run_lky_eval.py`: evaluation runner.

## Setup

1. Create a virtual environment.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env` and set your Gemini API key.
4. Prepare the permitted source documents and update the manifest.
5. Build the index:

   ```bash
   python src/ingest_lky.py
   ```

6. Run the chatbot:
   ```bash
   streamlit run ui/app_lky.py
   ```
7. Run an evaluation case:
   ```bash
   python eval/run_lky_eval.py --case E01
   ```
