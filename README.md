### AI Doctor – Quick Start

Minimal instructions for running the project with a Python virtual environment.

---

### 1. Create and activate venv

From the `AI` folder:

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux
```

---

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 3. Configure environment variables

Create a `.env` file in the `AI` folder (same place as `gradio_app.py`):

```text
GROQ_API_KEY=your_groq_key_here
ELEVENLABS_API_KEY=your_elevenlabs_key_here
```

---

### 4. Run the web app (FastAPI + HTML/JS)

```bash
uvicorn backend.main:app --reload
```

Then open in your browser:

```text
http://127.0.0.1:8000/
```

---

### 5. (Optional) Run the legacy Gradio UI

```bash
python gradio_app.py
```

Browser:

```text
http://127.0.0.1:7860
```

