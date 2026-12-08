# SourceMind AI

SourceMind AI is a document-grounded research and study assistant built with **Streamlit** and **Google Gemini 2.5 Flash**.

## Features

- Upload multiple PDF, DOCX, TXT, Markdown, and CSV files.
- Add public webpages or paste text as sources.
- Extract text and split long documents into overlapping passages.
- Retrieve relevant passages using TF-IDF and cosine similarity.
- Ask questions about your sources with Gemini 2.5 Flash.
- View retrieved passages and source labels with each answer.
- Generate study guides, summaries, flashcards, MCQ quizzes, Mermaid mind maps, podcast scripts, presentation outlines, and research reports.
- Download generated Studio outputs as Markdown.
- Remove individual sources or clear the current notebook.

## Limitations of this MVP

This is an initial version, not a complete NotebookLM clone.

- Sources, chat history, and generated outputs are stored in Streamlit session state, not a permanent database. They may reset when the session restarts.
- Retrieval uses TF-IDF lexical matching, not semantic embeddings. Questions using different vocabulary may retrieve weak passages.
- Scanned/image-only PDFs need OCR, which is not included.
- Some login-protected, JavaScript-heavy, or blocked webpages cannot be extracted.
- Podcast output is a written script; it does not generate audio.
- Source labels are provided to Gemini as context. Verify important claims and citations against the original documents.
- Relevant document passages are sent to Google's Gemini API. Do not upload confidential material unless you are comfortable with that processing.

## 1. Create the GitHub repository

1. Sign in at [GitHub](https://github.com/).
2. Create a repository named `SourceMind-AI`.
3. Choose Public or Private.
4. Upload `app.py`, `requirements.txt`, and `README.md` from this project.

## 2. Get a Gemini API key

1. Visit [Google AI Studio](https://aistudio.google.com/apikey).
2. Create an API key.
3. Keep it private. Never paste it into `app.py`, commit it to GitHub, or share it in screenshots.

## 3. Run locally (optional)

Use Python 3.10 or newer.

```bash
python -m venv .venv
pip install -r requirements.txt
```

Set your key and start Streamlit.

**macOS/Linux**
```bash
export GEMINI_API_KEY="your_api_key"
streamlit run app.py
```

**Windows PowerShell**
```powershell
$env:GEMINI_API_KEY="your_api_key"
streamlit run app.py
```

For quick testing, the app also has a password-style API-key field in the sidebar. It is session-only.

## 4. Deploy with Streamlit Community Cloud

1. Push the three files to GitHub.
2. Visit [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in with GitHub and create a new app.
4. Select your repository, branch, and `app.py` as the main file.
5. In the app's **Secrets** settings, add:

```toml
GEMINI_API_KEY = "your_api_key_here"
```

6. Deploy. Streamlit Cloud installs dependencies from `requirements.txt`.

Never commit your real API key to GitHub.

## Project structure

```text
SourceMind-AI/
├── app.py
├── requirements.txt
└── README.md
```

## How it works

1. **Ingestion:** extract text from uploaded documents, webpages, or pasted text.
2. **Chunking:** divide long source text into overlapping passages.
3. **Retrieval:** TF-IDF and cosine similarity select passages relevant to the question.
4. **Generation:** send those passages to Gemini 2.5 Flash with instructions to answer from the sources and cite source labels.
5. **Studio:** use task-specific prompts to transform source material into study and research outputs.

## Troubleshooting

- **Missing API key:** add `GEMINI_API_KEY` to Streamlit Cloud Secrets or enter it in the sidebar.
- **API/quota error:** check the key, Gemini model availability, quota, and Google AI Studio project.
- **Weak retrieval:** try a more specific question using words present in your sources.
- **PDF has no text:** it may be scanned; OCR is not included in this version.
- **Webpage cannot be added:** try a public article URL that returns standard HTML.

## License

No license is specified. Add a license file if you intend to publish or redistribute the project under particular terms.
