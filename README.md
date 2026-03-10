# novushackathon
This is a comprehensive README file for your **MedMap AI** project. It is structured in Markdown (`.md`) format, making it perfect for a GitHub repository or project documentation.

---

# MedMap AI: Intelligent Medical Triage & Prescription System

MedMap AI is a full-stack Flask application designed to bridge the gap between patients and doctors using Local LLMs (Ollama). It automates symptom analysis, medicine extraction from documents, and intelligent prescription generation.

## 🚀 Features

* **AI Symptom Analysis:** Uses `llama3.2` to define medical conditions based on patient-provided symptoms.
* **OCR & Document Parsing:** Extract medicine details directly from PDFs or Images (JPG/PNG) using `pytesseract` and AI.
* **Intelligent Prescriptions:** Doctors can generate prescriptions with AI-verified safety checks and automated dosage instructions.
* **Dynamic Database:** Tracks patients, doctors, consultations, and a comprehensive medicine inventory using SQLite.
* **PDF Generation:** Automatically generates professional medical prescription reports with cost calculations and patient instructions.
* **Knowledge Base Integration:** Supports a training database to ground AI responses in specific medical documents.

---

## 🛠️ Tech Stack

* **Backend:** Python (Flask)
* **Database:** SQLite3
* **AI Engine:** Ollama (`llama3.2`)
* **OCR:** Tesseract OCR
* **PDF Handling:** PyPDF2 (Reading) & ReportLab (Generating)
* **Image Processing:** Pillow (PIL)

---

## 📋 Prerequisites

1. **Python 3.8+** installed.
2. **Ollama** installed and running locally.
* Pull the model: `ollama pull llama3.2`


3. **Tesseract OCR** installed on your system.
* *Windows:* Install via [UB-Mannheim](https://www.google.com/search?q=https://github.com/UB-Mannheim/tesseract/wiki).
* *Linux:* `sudo apt install tesseract-ocr`



---

## 🔧 Installation & Setup

1. **Clone the repository:**
```bash
git clone <your-repo-url>
cd medmap-ai

```


2. **Install Python dependencies:**
```bash
pip install flask requests PyPDF2 Pillow pytesseract reportlab

```


3. **Initialize Databases:**
The script automatically creates `medmap_ai.db` and `medmap_training.db` upon the first run.
4. **Run the Application:**
```bash
python app.py

```


The server will start at `http://127.0.0.1:5000`.

---

## 📁 Project Structure

```text
├── app.py                # Main Flask Application & API Routes
├── medmap_ai.db          # Primary Database (Patients, Meds, Rx)
├── medmap_training.db    # AI Training Context Database
├── static/
│   ├── medicine_photos/  # Uploaded medicine images
│   └── (CSS/JS files)
├── templates/
│   └── index.html        # Main Frontend UI
└── README.md             # Project Documentation

```

---

## 🔌 API Endpoints (Highlights)

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/patient/ask` | `POST` | Analyzes symptoms and returns a condition. |
| `/api/medicines/extract` | `POST` | Extracts medicine data from uploaded PDF/Images. |
| `/api/doctor/auto_fill` | `POST` | AI matches meds to condition with safety verification. |
| `/api/prescriptions/<id>/pdf` | `GET` | Generates a downloadable PDF prescription. |

---

## ⚠️ Important Notes

* **Ollama Connection:** Ensure Ollama is serving at `http://localhost:11434`.
* **Safety:** This application is a **prototype** for educational/development purposes. Always consult a real medical professional for health concerns.
* **Static Folder:** Ensure a `static/medicine_photos` directory exists to avoid errors during image uploads.

---

**Would you like me to help you create the `index.html` or the CSS file to match this backend?**
