# Contract rules and experimental baseline

The UI matches English text using patterns and caps matches at five per type. Risk thresholds are heuristic. Scanned or unusual contracts may be missed. Never use for automated legal decisions. Optional law-ai/InLegalBERT weights are external and separate from the extraction path.

For a separate deterministic multinomial Naive Bayes comparison, choose one clause type. Use licensed, de-identified contracts grouped by document family before splitting. Reserve validation for tuning and test once. Run `python train.py train.jsonl model.json` with text and label (1 present, 0 absent). Use train.predict for inference. No trained artifact, population accuracy or licensed corpus is bundled.
