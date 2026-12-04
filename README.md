# NLP Project II — Turkish-to-English Translation

This project translates 100 Turkish sentences into English using `phi3:latest` with local Ollama. It compares temperatures 0.1, 0.7, and 1.2 using BLEU, METEOR, and chrF.

## Setup

Make sure Ollama is running and `phi3:latest` is installed.

```cmd
py -m pip install sacrebleu nltk matplotlib
py -m nltk.downloader wordnet
```

## Run the project

The selected 100 sentence pairs are included in `test_pairs.csv`.

```cmd
py run_experiment.py
py evaluate_results.py
py demo.py
py defense_experiment.py
```

- `run_experiment.py` resumes from `results.csv` if results already exist.
- `evaluate_results.py` calculates scores and creates the temperature graph.
- `demo.py` runs the live translation tests.
- `defense_experiment.py` compares two references for the same model output.

## Dataset and report

- Dataset: [ManyThings / Tatoeba](https://www.manythings.org/anki/)
- Report: [report.pdf](report.pdf)

To recreate `test_pairs.csv`, place `tur-eng.zip` in the project folder and run `py prepare_data.py`.