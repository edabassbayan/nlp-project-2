import csv
from pathlib import Path

from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF


project_folder = Path(__file__).resolve().parent
bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
chrf = CHRF(char_order=6, word_order=0, beta=2)
tokenizer = TreebankWordTokenizer()

with (project_folder / "results.csv").open(
    encoding="utf-8-sig", newline=""
) as file:
    rows = list(csv.DictReader(file))

for row in rows:
    reference = row["reference_en"]
    translation = row["translation"]

    row["sentence_bleu"] = round(
        bleu.sentence_score(translation, [reference]).score, 2
    )
    row["sentence_chrf"] = round(
        chrf.sentence_score(translation, [reference]).score, 2
    )
    row["sentence_meteor"] = round(
        100 * single_meteor_score(
            tokenizer.tokenize(reference),
            tokenizer.tokenize(translation),
        ),
        2,
    )
    row["chrf_minus_bleu"] = round(
        row["sentence_chrf"] - row["sentence_bleu"], 2
    )

rows.sort(key=lambda row: row["chrf_minus_bleu"], reverse=True)

with (project_folder / "sentence_scores.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

for row in rows[:10]:
    print(f"\nID {row['id']} | temperature {row['temperature']}")
    print(f"TR: {row['source_tr']}")
    print(f"REF: {row['reference_en']}")
    print(f"OUT: {row['translation']}")
    print(
        f"BLEU={row['sentence_bleu']:.2f} | "
        f"METEOR={row['sentence_meteor']:.2f} | "
        f"chrF={row['sentence_chrf']:.2f}"
    )

print("\nAll sentence scores saved to sentence_scores.csv.")