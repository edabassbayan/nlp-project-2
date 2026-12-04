import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF

from run_experiment import temperatures


project_folder = Path(__file__).resolve().parent


def main():
    with (project_folder / "test_pairs.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        pairs = list(csv.DictReader(file))

    with (project_folder / "results.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        results = list(csv.DictReader(file))

    expected_ids = {pair["id"] for pair in pairs}
    if len(expected_ids) < 100 or len(expected_ids) != len(pairs):
        raise SystemExit("The experiment needs at least 100 unique pair IDs.")

    tokenizer = TreebankWordTokenizer()
    bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=False)
    chrf = CHRF(char_order=6, word_order=0, beta=2)
    scores = []

    for temperature in temperatures:
        rows = [row for row in results if row["temperature"] == temperature]
        actual_ids = {row["id"] for row in rows}

        if actual_ids != expected_ids or len(rows) != len(pairs):
            raise SystemExit(
                f"Incomplete or duplicate results at temperature {temperature}. "
                "Run run_experiment.py again before calculating scores."
            )

        references = [row["reference_en"] for row in rows]
        translations = [row["translation"] for row in rows]

        # SacreBLEU expects one list per set of references.
        bleu_score = bleu.corpus_score(translations, [references]).score
        chrf_score = chrf.corpus_score(translations, [references]).score

        meteor_scores = [
            single_meteor_score(
                tokenizer.tokenize(reference),
                tokenizer.tokenize(translation),
                alpha=0.9,
                beta=3.0,
                gamma=0.5,
            )
            for reference, translation in zip(references, translations)
        ]

        summary = {
            "temperature": float(temperature),
            "sentence_count": len(rows),
            "BLEU": bleu_score,
            "METEOR": mean(meteor_scores) * 100,
            "chrF": chrf_score,
        }
        scores.append(summary)

        print(
            f"{temperature} | n={len(rows)} | "
            f"BLEU={summary['BLEU']:.2f} | "
            f"METEOR={summary['METEOR']:.2f} | "
            f"chrF={summary['chrF']:.2f}"
        )

    metrics = {
        "scores": scores,
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
        "meteor_settings": {
            "nltk_version": nltk.__version__,
            "tokenizer": "TreebankWordTokenizer",
            "lowercase": True,
            "stemmer": "PorterStemmer",
            "synonyms": "English WordNet",
            "alpha": 0.9,
            "beta": 3.0,
            "gamma": 0.5,
            "aggregation": "mean of sentence scores multiplied by 100",
        },
    }

    with (project_folder / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    x_values = [row["temperature"] for row in scores]
    figure, axis = plt.subplots(figsize=(7, 4))

    for metric in ("BLEU", "METEOR", "chrF"):
        axis.plot(x_values, [row[metric] for row in scores], marker="o", label=metric)

    axis.set_title("Translation scores by temperature")
    axis.set_xlabel("Temperature")
    axis.set_ylabel("Score (0–100)")
    axis.set_xticks(x_values)
    axis.set_ylim(0, 100)
    axis.grid(axis="y", alpha=0.3)
    axis.legend()

    figure.tight_layout()
    figure.savefig(project_folder / "temperature_metrics.png", dpi=200)
    plt.close(figure)

    print("Saved metrics.json and temperature_metrics.png.")


if __name__ == "__main__":
    main()