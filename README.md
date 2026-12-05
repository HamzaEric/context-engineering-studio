# Context Engineering Studio

An interactive **sandbox** built with Python, OpenAI, and Streamlit to test and visualize how AI agents remember information over long conversations without running out of memory or wasting tokens.

Instead of just hoping an AI remembers something said 80 messages ago, this playground lets you tweak how conversation history is packed, toggle different memory techniques on and off, and see exactly what gets sent to the model.

## What You Can Do in This Sandbox

1. **Test Long-Conversation Memory (Live X-Ray):**
   * Start with a pre-loaded **94-turn incident conversation** where a key clue (`"blame_partition": "shard-19"`) was buried back at Turn 82.
   * Ask the AI *"Which partition ended up carrying the blame?"* at Turn 95 and open the **Context X-Ray** below the answer to inspect the exact tokens sent to OpenAI.
2. **Play With the 5 Memory Controls:**
   * Use the sidebar sliders and checkboxes to shrink the token budget or turn individual layers on and off in real time:
     * **1. CAP:** Trims overly long tool outputs (keeps the start and end, skips the noisy middle).
     * **2. PIN:** Locks important system rules and critical facts so they never get forgotten.
     * **3. RETRIEVE:** Searches older, dropped messages by keyword and tacks the best matches onto the end of the prompt.
     * **4. WINDOW:** Keeps the most recent messages that still fit in the remaining space.
     * **5. SUMMARIZE:** Maintains a short rolling summary of older history, refreshed every few turns.
3. **Compare 6 Setups Side-by-Side (Ablation Lab):**
   * Run a one-click benchmark across 31 hidden facts to see how a basic chat history compares against sliding windows and the full 5-stage pipeline.

## Quickstart (Run Locally)

### 1. Clone & Set Up Python
```powershell
git clone https://github.com/HamzaEric/context-engineering-studio.git
cd context-engineering-studio
python -m venv .venv
```

Activate the environment:
* **Windows:** `.venv\Scripts\Activate.ps1`
* **Mac / Linux:** `source .venv/bin/activate`

### 2. Install Packages
```powershell
pip install -r requirements.txt
```

### 3. Add Your API Key
Copy `.env.example` to `.env` and add your OpenAI key (kept strictly on the backend, never shown in the UI):
```env
AI_KEY=sk-your-openai-api-key-here
AI_URL=https://api.openai.com/v1
AI_MODEL=gpt-4.1-mini
```

### 4. Generate Sample Data & Start the App
```powershell
python -m data.incident_generator
streamlit run app.py
```

## Project Layout

* `app.py` — The two-tab Streamlit playground UI.
* `src/pipeline.py` — Combines the 5 context layers into the final prompt.
* `src/layers/` — Separate, easy-to-read files for `cap.py`, `pin.py`, `retrieve.py`, `window.py`, and `summarize.py`.
* `src/harness.py` — Runs the 6-way comparison benchmark.
* `data/incident_generator.py` — Builds the 100-turn practice conversation with 31 planted clues.
* `store/db.py` — Saves chat turns, summaries, and token stats in a local SQLite database.

## Deploying to Streamlit Cloud

1. Push this repo to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), pick this repository, and set `app.py` as the main file.
3. Under **Advanced settings → Secrets**, paste your `AI_KEY`, `AI_URL`, and `AI_MODEL`, then click **Deploy**.
