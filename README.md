# Brand Brief RAG Assistant

A retrieval-augmented generation (RAG) system that answers questions about brand briefs. Ask something like *"What is the tagline of Gullak Go?"* and it finds the right part of the right document, sends only that text to an LLM, and replies with a short answer and a citation (file name and page).

If the answer is not in the documents, it says **"I could not find this in the documents."** instead of guessing.

<!-- Add a screenshot of a question and answer from the notebook here, for example: -->
<!-- ![Example answer](images/example_answer.png) -->

## Why this project
Marketing and production teams work from brand briefs: tone of voice, audience, do's and don'ts, campaign dates. Finding one fact usually means opening several PDFs. This project shows how a RAG system can answer such questions with a source, and how to measure whether its answers can be trusted.

## Example
```
Q: What is the tagline of Gullak Go?
A: The tagline of Gullak Go is "Spare change, big plans." [03_Gullak_Go_Brief.pdf, page 1]

Q: What is the price of Bitcoin today?
A: I could not find this in the documents.
```

## Data
Five **fictional** two-page brand briefs, written for this project so the correct answers are known and no client data is used:

| Brief | Category |
|---|---|
| Dhara Fresh Dairy | Packaged milk and dairy |
| Nivaas Homes | Residential real estate |
| Gullak Go | Savings app |
| Kettle & Kin | Premium loose-leaf tea |
| Stride Lab | Running footwear |

Each brief has the same sections: brand snapshot, target audience, tone of voice, key messages, do's and don'ts, campaign dates and a disclaimer. The PDFs are in the `data/` folder.

## How it works

```
PDFs -> text by page -> chunks (+ brand name) -> embeddings -> Chroma
Question -> embedding -> 4 closest chunks -> distance check -> LLM -> answer + sources
```

1. **Load:** PyMuPDF reads every PDF page by page and keeps the file name and page number (10 pages).
2. **Chunk:** each page is split into chunks of 800 characters with a 150-character overlap (23 chunks).
3. **Add the brand name:** every chunk starts with `Brand: <name>.` so that a chunk such as "Calm, thoughtful and gently literary" can be matched to the right brand.
4. **Embed and store:** the `all-MiniLM-L6-v2` sentence-transformers model turns each chunk into a vector. The vectors are stored in Chroma with cosine distance, together with the source file and page number.
5. **Retrieve:** the question is embedded the same way and the 4 closest chunks are returned with their distance (lower is closer).
6. **Refuse when unsure:** if the closest chunk has a distance above **0.68**, the system refuses without calling the LLM.
7. **Generate:** the 4 chunks go to a Gemini model with an instruction to answer only from the context, cite the source, and reply exactly "I could not find this in the documents." when the answer is missing.

## Design decisions

| Decision | Reason |
|---|---|
| 800-character chunks with 150 overlap | Large enough to hold most of a section, small enough to stay focused. The overlap keeps sentences cut at a boundary |
| Brand name inside every chunk | The five briefs share the same structure, so without it many chunks look alike |
| Threshold measured, not guessed | On a calibration set, the highest distance of an answerable question was 0.616 and the lowest of an unanswerable one was 0.78, so 0.68 sits in the gap |
| LLM call isolated in one `generate()` function | The provider can be swapped by changing one function |
| Retry, fallback model and model discovery | Free API tiers return rate-limit (429) and busy (503) errors, and model names are retired over time. The notebook lists the models available to your key, tests them, and picks working ones |
| Local embedding model | Free, no API calls, fast on a small corpus |

## Evaluation
The notebook contains a **25-question evaluation set**:
- **20 answerable questions** (4 per brief, from both pages and different sections), each with the expected source page and key words that a correct answer must contain.
- **5 unanswerable questions:** 2 off-topic (for example, the price of Bitcoin) to test the distance threshold, and 3 on-topic but not in the briefs (for example, a support phone number) to test whether the prompt makes the model refuse.

Three metrics are reported:
- **Retrieval hit rate:** the expected page appears in the top 4 results.
- **Answer accuracy:** the model answers and the answer contains all the expected key words.
- **Refusal accuracy:** unanswerable questions are refused.

### Results
<!-- Fill this table with the real numbers after you run the evaluation cells. -->

| Metric | Score |
|---|---|
| Retrieval hit rate | XX% (XX/20) |
| Answer accuracy | XX% (XX/20) |
| Refusal accuracy | XX% (XX/5) |

<!-- Optional: add a short note on which questions failed and why. -->

## How to run

The project runs in **Google Colab** (the free CPU runtime is enough).

1. Open `rag_experiments.ipynb` in Google Colab.
2. Upload the `data/` folder with the five PDFs to your Google Drive.
3. In the second cell, set `DATA_DIR` to the path of that folder in your Drive, and `DB_DIR` to a folder where the vector database can be stored.
4. Get a free API key from [Google AI Studio](https://aistudio.google.com), then add it in Colab under **Secrets** (key icon in the left sidebar) with the name `GEMINI_API_KEY` and notebook access turned on. Do not paste the key into a cell.
5. Run the cells from top to bottom. If a model name returns a 404 error, run the model discovery cell again, as Google retires models from time to time.

To run it somewhere other than Colab, install the dependencies with `pip install -r requirements.txt` and replace the Colab-specific Drive and Secrets lines with your own paths and an environment variable.

## Limitations
- The corpus is tiny (5 fictional documents, 10 pages), so the results do not predict how it would perform on large real-world document sets.
- Answer accuracy is scored with a simple key-word check. A correct answer worded differently can be marked wrong, so the failures should be read by hand.
- Chunks are cut every 800 characters, not by section heading, so a section can be split across two chunks.
- The system depends on free API tiers, which have rate limits and can be busy. Model names change, so the model discovery cell may be needed again.
- Questions should name the brand. A question such as "What is the tone of voice?" is ambiguous across five briefs.

## Future improvements
- Chunk by section heading (the briefs have numbered sections) and compare the evaluation scores with the current method
- Add a brand filter so a question searches only one brief
- Try hybrid search (keyword plus vector) and a larger embedding model
- Build a Gradio or Streamlit interface and deploy it
- Show the retrieved text next to each answer so users can verify it

## Tech stack
Python, PyMuPDF, sentence-transformers, ChromaDB, Google Gemini API (google-genai), pandas, Google Colab

## License
Released under the [MIT License](LICENSE).

## Author
**Chithra Karravula**
- GitHub: [Chithrakarravula](https://github.com/Chithrakarravula)
- LinkedIn: [ADD-YOUR-LINKEDIN-URL](ADD-YOUR-LINKEDIN-URL)
