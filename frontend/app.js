const API_BASE_URL = "";

let sessionState = null;
let chatHistory = [];
let recordedAudioBlob = null;
let mediaRecorder = null;
let audioChunks = [];

function select(el) {
  return document.querySelector(el);
}

function setText(id, value) {
  const el = select(id);
  if (el) el.textContent = value || "";
}

function showError(id, msg) {
  const el = select(id);
  if (!el) return;
  if (msg) {
    el.textContent = msg;
    el.classList.remove("hidden");
  } else {
    el.textContent = "";
    el.classList.add("hidden");
  }
}

function setConfidence(value) {
  const pct = Math.round((value || 0) * 100);
  const fill = select("#confidence-fill");
  const label = select("#confidence-label");
  if (fill) fill.style.width = `${pct}%`;
  if (label) label.textContent = `${pct}%`;
}

function renderChat() {
  const box = select("#chatbox");
  if (!box) return;
  box.innerHTML = "";
  (chatHistory || []).forEach((msg) => {
    const div = document.createElement("div");
    div.className = `chat-message ${msg.role}`;
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble";
    bubble.textContent = msg.content || "";
    div.appendChild(bubble);
    box.appendChild(div);
  });
  box.scrollTop = box.scrollHeight;
}

async function analyze() {
  const analyzeButton = select("#analyze-button");
  if (!analyzeButton) return;

  analyzeButton.disabled = true;
  analyzeButton.textContent = "Analyzing...";
  showError("#analysis-error", "");

  const formData = new FormData();

  const audioInput = select("#audio-input");
  const imageInput = select("#image-input");
  const audioFile = audioInput && audioInput.files[0];
  const imageFile = imageInput && imageInput.files[0];

  if (recordedAudioBlob) {
    const recFile = new File([recordedAudioBlob], "recording.webm", {
      type: recordedAudioBlob.type || "audio/webm",
    });
    formData.append("audio", recFile);
  } else if (audioFile) {
    formData.append("audio", audioFile);
  }
  if (imageFile) formData.append("image", imageFile);

  formData.append("patient_id", select("#patient-id")?.value || "");
  formData.append("patient_name", select("#patient-name")?.value || "");
  formData.append("age", select("#patient-age")?.value || "");
  formData.append("sex", select("#patient-sex")?.value || "");
  formData.append("date_of_birth", select("#patient-dob")?.value || "");
  formData.append("phone_no", select("#patient-phone")?.value || "");
  formData.append("address", select("#patient-address")?.value || "");

  try {
    const res = await fetch(`${API_BASE_URL}/api/analyze`, {
      method: "POST",
      body: formData,
    });
    if (!res.ok) throw new Error("Request failed");
    const data = await res.json();

    sessionState = data.session_state || null;
    chatHistory = data.chat_history || [];
    renderChat();

    setText("#transcript-output", data.transcript);
    setText("#doctor-output", data.doctor_text);
    setText("#treatment-output", data.treatment);
    setText("#medicine-output", (data.medicine || []).join(", "));
    setText("#safety-output", data.safety_notes);
    setConfidence(data.final_confidence || 0);
    setText("#triage-output", data.triage_action || "");

    const audioEl = select("#voice-output");
    if (audioEl) {
      if (data.audio_url) {
        audioEl.src = data.audio_url;
        audioEl.classList.remove("hidden");
      } else {
        audioEl.removeAttribute("src");
      }
    }
  } catch (err) {
    showError(
      "#analysis-error",
      "Something went wrong while analyzing. Please check your API keys and try again."
    );
  } finally {
    analyzeButton.disabled = false;
    analyzeButton.textContent = "Analyze";
  }
}

function initRecording() {
  const recordButton = select("#record-button");
  const status = select("#record-status");
  if (!recordButton || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    return;
  }

  recordButton.addEventListener("click", async () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      recordButton.textContent = "Record";
      recordButton.classList.remove("recording");
      if (status) {
        status.textContent = "Recording captured. It will be used when you click Analyze.";
      }
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      recordedAudioBlob = null;
      mediaRecorder = new MediaRecorder(stream);

      mediaRecorder.ondataavailable = (e) => {
        if (e.data.size > 0) {
          audioChunks.push(e.data);
        }
      };

      mediaRecorder.onstop = () => {
        recordedAudioBlob = new Blob(audioChunks, { type: "audio/webm" });
      };

      mediaRecorder.start();
      recordButton.textContent = "Stop";
      recordButton.classList.add("recording");
      if (status) {
        status.textContent = "Recording… click Stop when you are done speaking.";
      }
    } catch {
      showError(
        "#analysis-error",
        "Microphone access was blocked. Please allow it or upload an audio file instead."
      );
      if (status) {
        status.textContent = "Microphone access blocked. Please allow it in your browser settings.";
      }
    }
  });
}

function initImagePasteAndDrop() {
  const dropzone = select("#image-dropzone");
  const imageInput = select("#image-input");
  const status = select("#image-status");
  if (!dropzone || !imageInput) return;

  function setStatus(msg) {
    if (status) status.textContent = msg || "";
  }

  function handleFiles(files) {
    const file = files && files[0];
    if (file && file.type.startsWith("image/")) {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(file);
      imageInput.files = dataTransfer.files;
      setStatus(`Selected: ${file.name || "pasted image"}`);
    }
  }

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("drag-over");
  });

  dropzone.addEventListener("dragleave", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("drag-over");
    if (e.dataTransfer && e.dataTransfer.files.length) {
      handleFiles(e.dataTransfer.files);
    }
  });

  window.addEventListener("paste", (e) => {
    if (!e.clipboardData) return;
    const items = e.clipboardData.items;
    for (let i = 0; i < items.length; i++) {
      const item = items[i];
      if (item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          handleFiles([file]);
          break;
        }
      }
    }
  });
}

async function sendChat(event) {
  event.preventDefault();
  const input = select("#chat-input");
  const sendButton = select("#chat-send-button");
  if (!input || !sendButton) return;

  const message = (input.value || "").trim();
  if (!message) return;

  if (!sessionState) {
    showError(
      "#analysis-error",
      "Please run an analysis first so the doctor has context."
    );
    return;
  }

  sendButton.disabled = true;

  try {
    const res = await fetch(`${API_BASE_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        chat_history: chatHistory || [],
        session_state: sessionState || {},
      }),
    });
    if (!res.ok) throw new Error("Chat request failed");
    const data = await res.json();
    chatHistory = data.chat_history || [];
    sessionState = data.session_state || sessionState;
    renderChat();
    input.value = "";
  } catch (err) {
    showError(
      "#analysis-error",
      "Chat is temporarily unavailable. Please try again."
    );
  } finally {
    sendButton.disabled = false;
  }
}

async function loadHistory(event) {
  event.preventDefault();
  const input = select("#history-patient-id");
  if (!input) return;
  const pid = (input.value || "").trim();
  if (!pid) {
    showError("#history-error", "Please enter a Patient ID.");
    return;
  }
  showError("#history-error", "");

  try {
    const res = await fetch(`${API_BASE_URL}/api/history/${encodeURIComponent(pid)}`);
    if (!res.ok) throw new Error("History request failed");
    const data = await res.json();
    setText("#history-output", data.history || "No history found.");
  } catch (err) {
    showError("#history-error", "Could not load history. Please try again.");
  }
}

function switchTab(tab) {
  document.querySelectorAll(".tab-button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tab);
  });
  document.querySelectorAll(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tab}`);
  });
}

function initTabs() {
  document.querySelectorAll(".tab-button").forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      if (tab) switchTab(tab);
    });
  });
}

function initViewHistoryButton() {
  const button = select("#view-history-button");
  const historyInput = select("#history-patient-id");
  const patientId = select("#patient-id");
  if (!button || !historyInput || !patientId) return;

  button.addEventListener("click", () => {
    if (patientId.value) {
      historyInput.value = patientId.value;
      switchTab("history");
      historyInput.focus();
    } else {
      switchTab("history");
    }
  });
}

function init() {
  const analyzeButton = select("#analyze-button");
  if (analyzeButton) {
    analyzeButton.addEventListener("click", analyze);
  }

  const chatForm = select("#chat-form");
  if (chatForm) {
    chatForm.addEventListener("submit", sendChat);
  }

  const historyForm = select("#history-form");
  if (historyForm) {
    historyForm.addEventListener("submit", loadHistory);
  }

  initTabs();
  initViewHistoryButton();
  initRecording();
  initImagePasteAndDrop();
}

document.addEventListener("DOMContentLoaded", init);

