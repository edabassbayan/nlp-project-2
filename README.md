\# NLP Project II — Turkish-to-English Translation



This project translates 100 Turkish sentences into English using `phi3:latest`

with local Ollama. It compares temperatures 0.1, 0.7, and 1.2 using BLEU,

METEOR, and chrF.



\## Setup



Make sure Ollama is running and `phi3:latest` is installed.



```cmd

py -m pip install sacrebleu nltk matplotlib

py -m nltk.downloader wordnet

```



\## Run the project



The selected 100 sentence pairs are included in `test\_pairs.csv`.



```cmd

py run\_experiment.py

py evaluate\_results.py

py demo.py

py defense\_experiment.py

```



`run\_experiment.py` resumes from `results.csv` if results already exist.

`evaluate\_results.py` calculates scores and creates the temperature graph.

`demo.py` runs the live translation tests.

`defense\_experiment.py` compares two references for the same model output.



The dataset comes from \[ManyThings / Tatoeba](https://www.manythings.org/anki/).

To recreate `test\_pairs.csv`, place `tur-eng.zip` in the project folder and run

`py prepare\_data.py`.



See \[report.pdf](report.pdf) for the methodology and results.

