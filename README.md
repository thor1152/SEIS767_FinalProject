# Power Tool Manuals

Double-click **run.cmd** in this folder or run `.\run.cmd` in PowerShell.
The launcher starts Qwen2.5‑3B Instruct on the CPU and opens Streamlit.
If the browser stays closed, use the local URL printed in the terminal.
Press Ctrl+C in that terminal to stop both processes.

Use the sidebar dropdowns in order. **Manufacturer** filters the available **Tool** names. **Model number (optional)** lists only the models for that tool. Leave the model blank when you do not know it. A tool with one matching model can answer immediately. If the tool name covers several models, the app asks you to choose the matching manual before answering.

Changing manufacturer or tool clears any model selection that no longer applies. You can also describe the tool directly in the chat.
The chat shows earlier turns, but each request starts fresh so the baseline never sees manual text.

- M12 drill
- What voltage does my 1/2" high torque impact use?
- What battery type does my M12 drill use?
- What is the rated voltage of the Makita XFD12?
- What are the rated voltage and overall length of the Makita XFD-12?
- What is the warranty and voltage for XFD12?
- DeWalt DWE575 - how to clean carbon brushes
- How long does the electric brake take on the DWE575SB?
- What is the rated voltage of the XFD13? (This model is outside the catalog.)
- What voltage is the Milwaukee 2504-20?
- What is the rated voltage of the Makita XML03?
- What is the maximum voltage of the DeWalt DCL040?

## Manual library

Description search matches the tool family, platform, size and features from tool_names.json. It accepts phrases such as “M12 drill,” “half-inch impact gun” and “DeWalt work light.” For several matches, choose **Matching tools**, then **Use this manual**. That tool stays selected in the sidebar for later RAG questions. An explicit model code takes priority.

Description matches are ranked by shared words. Tool family matches receive 4 points each, battery platform matches 3, size matches 2, and feature matches 1. A result must match at least one requested family and platform when those are specified. Sizes and features improve the order without excluding other matches. For example, “M12 brushless hammer drill” shows the hammer drill first and the ordinary drill afterward even if the names omit “brushless.” Manufacturer selections and explicit model codes remain exact filters.

The loaded manuals include two M12 drill variants and two DeWalt 1/2-inch impact wrench variants. Choices distinguish hammer drilling, a detent pin and a hog ring. “High torque impact” is accepted as a search description for the impact wrench family. Some retail kits have a different model suffix.

The baseline receives the original question. Manufacturer and tool selections apply to RAG. Omitting the tool description therefore gives the baseline less context.

| Manufacturer | PDFs | Model codes |
| --- | ---: | ---: |
| DeWalt | 22 | 126 |
| Makita | 8 | 9 |
| Milwaukee | 12 | 42 |

The December 13 import added 40 operating manuals and instruction sheets to the two original PDFs. The catalog keeps distinct revisions and shared manuals. A model code may refer to a tool, battery, charger or accessory. Check the PDF and revision against your specific tool. Some pages cover several models or languages.

`manual-import.csv` records each of the 69 unique source files, its source URL, SHA-256 hash and project filename or exclusion category. Parts lists, sales flyers, the general safety guide and the safety data sheet remain in the scraper library. This import is a local snapshot.

After the first build, `manual-index.npz` stores passages and embeddings for faster startup. Restart after changing PDFs or catalog entries. The app checks the files and rebuilds the index when needed.

## Follow the code

1. `ingestion.py` opens the PDFs named in `manuals.json`. It keeps each chunk on one PDF page, joins wrapped text and groups related specification rows.
2. `search.py` uses MiniLM to embed the chunks. Streamlit keeps these vectors in memory. Search accepts codes such as DWE575, DWE-575 and DWE 575 while preserving variant suffixes. It checks terms and units, then ranks passages using 70% cosine similarity and 30% keyword coverage. Questions joined by “and” can retrieve separate passages for each part.
3. `agents.py` asks the baseline for one to three sentences, aiming for fewer than 60 words. It gets no manual text and has no application token cap. The RAG agent compares up to three passages in one Qwen request. The server limits its reply to a support label and passage numbers. Python retains direct specification table matches and displays original PDF text with a filename and one-based page for each excerpt.
4. `summarize_findings` in `agents.py` makes a second Qwen request to write a short summary in its own words, using only the selected excerpts. The interface attaches excerpt references such as [1] and displays the original PDF filenames and pages. It skips NONE and RELATED results. Partial answers must say what the selected excerpts leave unresolved.
5. `tool_lookup.py` identifies tools using `tool_names.json`. It checks model codes first and asks the user to choose when several manuals match.
6. `app.py` displays the summary above the cited excerpts and logs both agents' performance. Partial answers are labeled. Use **View PDF page** to inspect the original wording, diagrams and surrounding instructions.

Qwen summaries are generated text. The app checks completion, any generated excerpt references and numerical values before displaying them. A failed check requests human review and leaves the original excerpts visible. These checks cannot establish that every generated statement follows from the evidence. Review the cited pages for technical decisions.

The baseline is unverified and can be wrong. Its response appears independently of the manual search. Qwen may express uncertainty on its own. Only the manual lookup requires a matching source. Partial guidance may leave out a requested detail or procedure. If Qwen rejects a passage matching all key terms with cosine similarity of at least 0.45, the app can label it as related text for review. Check the original page before relying on a result.

## Read the timings

`logs/timings.csv` contains two rows per question with the same timestamp. Choosing a tool after an ambiguous description adds a RAG row for the completed lookup. Tool choices use zero model tokens. No question or answer text is saved to this CSV.

- `total_s` measures one agent from start to finish. The agents run in sequence. Startup, indexing and page rendering are excluded.
- `retrieval_s` includes query embedding and similarity search. `model_s` adds the complete local requests for selection and summary generation. Server prompt processing and generation times are summed in milliseconds when available.
- Input, output and total tokens come from Qwen. RAG totals include both evidence selection and summary generation. The displayed PDF excerpts and MiniLM tokens are excluded. A skipped model call costs zero tokens.
- The existing CSV records the first displayed citation and its cosine similarity. The app shows every selected citation. The old `withheld` column stays false for new rows so existing logs remain readable. Similarity measures text relevance, not factual accuracy.

## Add a manual

Place a text-based PDF in `manuals/`, add its filename to `manuals.json` and restart. For example, the value for a new filename could be `{"manufacturer": "Example", "models": ["ABC123"]}`. Add a name for each new model in tool_names.json to enable description searches. Use uppercase model codes or Milwaukee catalog numbers such as `2905-20` and `48-59-1808`. Optional `pages` limits ingestion to selected PDF pages, `table_pages` enables grid extraction and `spec_pages` reads Milwaukee specifications with dotted lines. There is no OCR.

The supplied catalog follows the English page choices in PowerTools. The DeWalt brake section only applies to DWE575SB. The cover and page 9 give inconsistent metric dimensions, so `exclude_text` skips the affected passages. Review those pages manually.

## Local dependencies and course references

This installation includes a Python 3.13 environment, the PDF library, MiniLM, the Qwen 3B Q4_K_M GGUF and the Windows llama.cpp server. For a fresh Python environment use `uv venv --python 3.13` and `uv pip install -r requirements.txt`. Keep the local `models/`, `runtime/` and `manuals/` directories with the project. The environment, index cache, runtime and model files are excluded from Git.

The implementation adapts the role-based prompts in Assignment 4, cosine similarity in Assignment 7 and normalized vectors in the completed Assignment 8 notebook under `Lectures/cleanup`. Lectures 6 and 7 inform dense retrieval and exact-term checks. PDF metadata, page extraction, MiniLM pooling and local model settings come from `PowerToolsFinalProject/power_tool_advisors`. The app uses functions and an in-memory index. There is no evaluation pipeline.
