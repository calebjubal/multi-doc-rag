# Ask your documents

Ask questions across several documents and see the file and page each answer came from.

![An answer with its source page, and a question the documents don't cover](docs/screenshot.png)

## What it does

- Reads PDF, TXT and Markdown files
- Shows the file and page number behind each answer
- Says it couldn't find something instead of guessing
- Works without an AI key by showing the matching passage
- Handles short follow-up questions

## Try it

```bash
pip install -r requirements.txt
streamlit run app.py
```

It opens with two sample policies from a fictional company, so you can ask a question straight away.

For written answers, copy `.env.example` to `.env` and add a key from any OpenAI-compatible provider. To also search by meaning, install `requirements-semantic.txt` instead. That download is large because it includes PyTorch.

## How it works

1. Each page is split into short passages that keep their file name and page number.
2. A question is matched to passages by word, and by meaning if that is installed.
3. Weak matches are dropped. If nothing is left, the AI model is never called.
4. Otherwise the model sees only the matching passages and must cite them by number.

The search and answer code is in `rag.py`, and the screens are in `app.py`. Run the tests with `pip install pytest` and `pytest`.

## Good to know

- Scanned PDFs need OCR first. The app tells you when a file has no readable text.
- With a key set, your question and the matching passages are sent to the AI provider you choose.
- The index lives in memory, which suits tens of documents rather than thousands.
- The tests use a stand-in for the AI model. Written answers have not been scored on a larger question set.
