# Training recipe (summary)

- Base: Qwen2.5-Coder-3B, fine-tuned by Abhijit Chowdhury.
- V1 dataset: 7,129 rows, about 2.56M tokens per epoch, 3 epochs (about 7.67M tokens total).
- Languages: Hinglish + English. Hinglish identity and LaTeX were not trained properly in V1 and are V2 limits.
- V2 target: a proper balanced retrain of about 50-60M tokens, including bug-fix-only corrected code, exact-selector CSS, complete interactive pages, IndexError explanation, Hinglish identity and refusal from the weights, details preservation, and not inventing ungiven details.
- Weights must answer: scripts and files in this repo are tools/system only, never a substitute for the model.
