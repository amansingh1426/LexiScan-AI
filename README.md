# LexiScan AI
**AI-Powered Contract Intelligence Platform**

LexiScan AI is a Streamlit-based legal contract analyzer that uses AI/NLP techniques and rule-based legal intelligence to turn dense PDF agreements into actionable insights.

## Why This Project Matters
- Accelerates legal review by surfacing high-risk clauses in seconds.
- Improves contract readability with plain-English explanations for non-legal users.
- Supports faster, data-informed decisions with risk scoring and comparative analysis.
- Demonstrates practical AI application in a real business workflow: document intelligence.

## Project Snapshot
LexiScan AI combines **NLP-driven legal text processing** with an interactive Streamlit interface to classify contract categories, extract critical clauses, score legal risk, explain dense language in plain English, and present actionable recommendations for faster contract review.

## Features
- **Detects** contract types such as employment, rental, service, NDA, supplier, and more.
- **Extracts** key legal clauses (termination, payment, liability, indemnity, confidentiality, etc.).
- **Assesses** clause-level risk as `high`, `medium`, or `low`.
- **Translates** legal language into plain English for faster understanding.
- **Flags** potential red flags and **recommends** safer negotiation points.
- **Calculates** a contract safety/confidence score with visual indicators.
- **Suggests** alternative clause wording for risky provisions.
- **Enables** basic Q&A through a chat-with-document interface.
- **Compares** multiple contracts through bulk analysis.

## Tech Stack
- Python
- Streamlit
- PyPDF2
- Hugging Face Transformers (InLegalBERT)
- PyTorch
- Pandas
- Plotly

## Demo
### Home
![LexiScan AI Home](./assets/home.png)

### Analysis Workflow
![Contract Analysis View](./assets/analysis.png)

### Red Flag Detection
![Red Flags](./assets/red-flags.png)

### Checklist
![Checklist](./assets/checklist.png)

### Confidence Score
![Confidence Score](./assets/confidence-score.png)

### Chat
![Chat Interface](./assets/chat.png)

### Bulk Analysis
![Bulk Contract Analysis](./assets/bulk-analysis.png)

### Architecture
![System Architecture](./assets/architecture.png)

## Installation
1. Clone the repository.
2. Move into the project folder.
3. Create and activate a virtual environment.
4. Install dependencies.
5. Run the Streamlit app.

```bash
git clone <your-repo-url>
cd "LexiScan AI"
python -m venv .venv
```

Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

macOS/Linux:
```bash
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Usage
1. Launch the app with `streamlit run app.py`.
2. Upload a PDF contract in **Full Contract Analysis** mode.
3. Review:
   - Plain Language
   - Red Flags
   - Checklist
   - Confidence Score
   - Alternatives
4. Use **Chat with Document** for quick clause questions.
5. Use **Bulk Analysis** to compare multiple contracts.

## Project Structure
```text
LexiScan AI/
|-- app.py
|-- requirements.txt
|-- PROJECT_CONTEXT_AND_RUN_GUIDE.md
|-- README.md
```

## Future Improvements
- Integrate advanced LLM-based legal reasoning for contextual clause interpretation.
- Improve OCR support for scanned/image-based contracts.
- Add authentication and role-based dashboards for team workflows.
- Export analysis reports to PDF/Docx for legal operations.
- Add automated tests and CI/CD for production readiness.

## Contributing
Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Commit clear, focused changes.
4. Open a pull request describing impact and testing.

## License
This project is currently unlicensed. Add a `LICENSE` file (recommended: MIT) before open-source distribution.

## Disclaimer
LexiScan AI is an assistive analysis tool and does not constitute legal advice.
