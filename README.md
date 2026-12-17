# LexiScan AI

[![CI](https://github.com/amansingh1426/LexiScan-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/amansingh1426/LexiScan-AI/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Find clauses in PDF contracts using regex patterns and review risk flags in Streamlit. Scores are hand-written rules, not probabilities. InLegalBERT loading is opt-in and does not drive extraction.

```mermaid
flowchart TD
    PDF --> Text
    Text --> Rules[Clause rules]
    Rules --> Review[Risk flags and review]
```

[Verification guide](docs/verification.md) · [Model card](docs/MODEL_CARD.md)

## Why This Project Matters
- Accelerates legal review by surfacing high-risk clauses for manual inspection.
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
- **Calculates** a contract heuristic risk score with visual indicators.
- **Suggests** alternative clause wording for risky provisions.
- **Enables** basic Q&A through a chat-with-document interface.
- **Compares** multiple contracts through bulk analysis.

## Tech Stack
- Python
- Streamlit
- pypdf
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

### Heuristic Score
![Heuristic Score](./assets/confidence-score.png)

### Chat
![Chat Interface](./assets/chat.png)

### Bulk Analysis
![Bulk Contract Analysis](./assets/bulk-analysis.png)

### Architecture
![System Architecture](./assets/architecture.png)

## Installation

Use Python 3.12 for the tested dependency set.

The default UI needs no downloaded weights. To experiment with model loading, install `requirements-model.txt` and set `LOAD_LEGAL_MODEL=1` before launching. This mode does not change clause predictions.
1. Clone the repository.
2. Move into the project folder.
3. Create and activate a virtual environment.
4. Install dependencies.
5. Run the Streamlit app.

```bash
git clone https://github.com/amansingh1426/LexiScan-AI.git
cd LexiScan-AI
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
   - Heuristic Score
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
- Benchmark extraction on independently annotated contracts.

## Contributing
Contributions are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Commit clear, focused changes.
4. Open a pull request describing impact and testing.

## Disclaimer
LexiScan AI is an assistive analysis tool and does not constitute legal advice.

## License and contact

[MIT](LICENSE) for original code. External models, data and media retain their own terms. [Aman Kumar Singh](https://github.com/amansingh1426) · [Report an issue](https://github.com/amansingh1426/LexiScan-AI/issues)
