# Verification

Run `python -m unittest discover -s tests`. For document-level micro scores, run `python evaluate.py heldout.jsonl` on one record per contract such as `{"text":"Notice is required.","labels":["notice"]}`. Report precision, recall and F1 with corpus size and revision. Fixtures only test behavior.

Use `docker build -t lex . && docker run -p 8501:8501 lex`. Next, compare independent annotations against the rules and experimental baseline.
