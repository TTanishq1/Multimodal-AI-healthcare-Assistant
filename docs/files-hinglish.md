### Project files – Hinglish explanation

Yeh file tumhe har important Python / frontend file ka role simple Hinglish mein samjhati hai.

---

### Root Python files

- **`gradio_app.py`**
  - Purana UI (Gradio based).
  - Abhi bhi kaam karta hai, lekin main focus naya web UI hai.
  - Gradio Blocks use karke audio/image + chat + history sab ek jagah pe dikhata hai.

- **`brain_of_the_doctor.py`**
  - Yeh pura “doctor ka dimaag” hai.
  - Groq LLM aur Groq vision ke saath kaam karta hai:
    - Image ko base64 mein encode karta hai.
    - Image + text ke saath multimodal request bhejta hai.
  - `GroqLLMClient` class yahin pe hai:
    - Prompt bhejkar structured JSON response back laati hai.
  - `get_multimodal_assessment(...)` function:
    - Image summary + audio transcript + patient history ko fuse karke
      ek combined diagnosis aur reasoning banata hai.

- **`voice_of_the_patient.py`**
  - Yeh module audio → text convert karta hai.
  - Groq Whisper model use karta hai:
    - Patient ki voice recording ko text transcript mein badal deta hai.

- **`voice_of_the_doctor.py`**
  - Yeh text → audio ka kaam karta hai.
  - ElevenLabs (ya fallback) use karke:
    - Doctor ka explanation ek MP3 file mein generate karta hai.

- **`app/api_local.py`**
  - Yeh main “orchestrator” function rakhta hai: `submit_record(...)`.
  - Step by step:
    1. Audio file ko transcribe karta hai (`voice_of_the_patient` se).
    2. Image ko summarize karta hai (`brain_of_the_doctor` se).
    3. `get_multimodal_assessment` call karke:
       - Fusion, confidence, triage, sab nikalta hai.
    4. History service se patient ka past data load/store karta hai.
    5. Ek final dict return karta hai jo UI ya backend directly use kar sakta hai.

---

### Services (`app/services/`)

- **`history_service.py`**
  - Patient visits ko store aur retrieve karta hai.
  - Har visit ke saath:
    - transcript, image summary, fusion result, timestamp, patient details, etc. save karta hai.

- **`fusion_service.py`**
  - Audio + image + history ka “fusion” logic.
  - Model ko prompt deta hai taaki:
    - Preliminary diagnosis
    - Recommended treatment
    - Medicines
    - Safety notes
    - Clinical reasoning
  - Sab structured form mein wapas aata hai.

- **`confidence_service.py`**
  - Different signals (image confidence, audio confidence, fusion confidence) ko combine karke:
    - Final confidence score banata hai.
    - Triage action (e.g. monitor, consult, urgent care) decide karta hai.

---

### New backend (FastAPI)

- **`backend/main.py`**
  - Naya HTTP backend – yahin se web frontend baat karta hai.
  - Endpoints:
    - `GET /health` – simple health check.
    - `POST /api/analyze` – main analysis endpoint:
      - Audio + image + patient details leta hai.
      - `submit_record(...)` call karta hai.
      - Doctor ka text aur voice output banata hai.
      - Chat ke liye initial state set karta hai.
    - `POST /api/chat` – chat endpoint:
      - Pehle se saved `session_state` + `chat_history` ke sath LLM se naya reply mangta hai.
    - `GET /api/history/{patient_id}` – patient history read karta hai.
    - Static serving:
      - `/static/audio/...` – doctor ke MP3 files.
      - `/frontend/...` – HTML/CSS/JS frontend.
      - `/` – redirect to `/frontend/`.

---

### Frontend files

- **`frontend/index.html`**
  - Pure HTML layout:
    - Header with app title + safety badge.
    - Tabs:
      - **Analysis** – 3 columns (input, results, chat).
      - **Patient history** – history lookup.
    - Input fields:
      - Audio upload/record.
      - Image upload/paste.
      - Patient details.
    - Results:
      - Transcript, doctor’s text, treatment, medicines, safety, confidence, triage, voice player.
    - Chat box:
      - Messages ki list + textarea + send button.

- **`frontend/style.css`**
  - Styling for:
    - Full‑width, spacious three‑column layout.
    - Medical feel (soft blue gradient, clean cards, subtle borders).
    - Tabs, buttons, chat bubbles, confidence bar.
    - Responsive design – chhoti screens pe columns stack ho jaate hain.

- **`frontend/app.js`**
  - Pure JavaScript logic:
    - `analyze()`:
      - FormData banata hai, `POST /api/analyze` call karta hai.
      - Response ko UI mein fill karta hai.
    - `sendChat()`:
      - `POST /api/chat` ke sath message + history + state bhejta hai.
      - Chat bubbles update karta hai.
    - `loadHistory()`:
      - `GET /api/history/{patient_id}` call karke history panel bhar deta hai.
    - Tabs switch aur “View history for this patient” ka shortcut handle karta hai.

---

### Docs (ye folder)

- **`docs/workflow-beginner.md`**
  - Poora project ka flow bilkul seedhe tareeke se batata hai:
    - Browser se request kahan jati hai.
    - Backend kya karta hai.
    - Kaun se Python modules kab call hote hain.
    - Frontend kaise response show karta hai.

- **`docs/files-hinglish.md`** (yehi file)
  - Har important file ka role Hinglish mein explain karti hai, taaki tum bina deep Python/JS background ke bhi samajh sako ki kya ho raha hai.

