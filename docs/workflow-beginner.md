### AI Doctor – Beginner Workflow (Step by Step)

1. **User opens the app**
   - Route: browser → `http://127.0.0.1:8000/`
   - FastAPI backend (`backend/main.py`) serves `frontend/index.html`.

2. **User fills the Analysis screen**
   - Adds:
     - **Audio**: records or uploads a voice description.
     - **Image (optional)**: pastes or uploads a medical image.
     - **Patient details**: ID, name, age, sex, DOB, phone, address.
   - Clicks **Analyze**.

3. **Frontend sends request to backend**
   - File: `frontend/app.js`
   - Action:
     - Collects all form fields into a `FormData` object.
     - Sends `POST /api/analyze` to FastAPI with audio, image, and patient fields.

4. **Backend orchestrates the medical pipeline**
   - File: `backend/main.py`
   - Steps:
     1. Saves audio and image into an `uploads/` folder.
     2. Creates an LLM client (`GroqLLMClient`) using `GROQ_API_KEY` (if configured).
     3. Calls `app.api_local.submit_record(...)` with:
        - `audio_filepath`
        - `image_filepath`
        - `patient_id`
        - `llm_client`
        - patient demographics (name, age, sex, etc.)

5. **Core medical engine runs**
   - File: `app/api_local.py`
   - Inside `submit_record`:
     - Uses `voice_of_the_patient.py` to **transcribe audio** via Groq Whisper.
     - Uses `brain_of_the_doctor.py` to **analyze the image** via Groq vision (or a safe fallback).
     - Uses `app/services/fusion_service.py` to **fuse** audio, image, and history.
     - Uses `app/services/confidence_service.py` to estimate **confidence** and **triage action**.
     - Uses `app/services/history_service.py` to **save the visit** for future history lookup.
   - Returns:
     - Transcript, fusion result, action result, and a `session_state` bundle.

6. **Backend builds patient‑friendly output**
   - File: `backend/main.py`
   - Tasks:
     - Converts fusion and action results into:
       - One clear **doctor explanation paragraph**.
       - Separate fields for treatment, medicines, safety notes, and triage.
     - Builds an `initial_assessment` block inside `session_state` for later chat.
     - Seeds `chat_history` with a warm doctor greeting.
     - Uses `voice_of_the_doctor.py` to generate a **spoken MP3** of the explanation and stores it under `static/audio/`.

7. **Backend responds to the frontend**
   - Response JSON includes:
     - `transcript`
     - `doctor_text`
     - `treatment`
     - `medicine` (list)
     - `safety_notes`
     - `final_confidence`
     - `triage_action`
     - `audio_url`
     - `chat_history`
     - `session_state`

8. **Frontend renders results**
   - File: `frontend/app.js`
   - UI updates:
     - Shows transcript, doctor response, treatment, medicines, safety, confidence bar, and triage text.
     - Sets the `<audio>` player `src` to `audio_url` so the user can play the doctor’s voice.
     - Renders `chat_history` as chat bubbles in the right‑hand column.

9. **User chats with the doctor**
   - User types a question in the chat box and hits **Send**.
   - Frontend sends `POST /api/chat` with:
     - `message`
     - `chat_history`
     - `session_state`
   - Backend:
     - Builds a full prompt using:
       - Initial assessment (diagnosis, treatment, etc.)
       - Conversation history
       - Current question
     - Calls `GroqLLMClient.generate(...)` to produce a friendly doctor reply.
     - Appends message + reply to `chat_history` and returns updated state.
   - Frontend:
     - Re‑renders chat with the new doctor answer.

10. **User views patient history**
    - On the **Patient history** tab:
      - User enters a Patient ID and clicks **Load history**.
    - Frontend sends `GET /api/history/{patient_id}`.
    - Backend:
      - Calls `get_patient_history` to load saved visits.
      - Formats a human‑readable timeline (visits, diagnosis, treatment, reasoning, confidence).
    - Frontend:
      - Displays this text in the history panel for review.

