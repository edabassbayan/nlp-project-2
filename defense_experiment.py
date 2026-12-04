import csv
from pathlib import Path

from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF


results_path = Path(__file__).resolve().parent / "results.csv"

with results_path.open(encoding="utf-8-sig", newline="") as file:
    rows = csv.DictReader(file)
    example = next(
        row for row in rows
        if row["id"] == "43" and row["temperature"] == "0.7"
    )

translation = example["translation"]
references = [
    ("Dataset reference", example["reference_en"]),
    ("Alternative reference", "After each meal, Tom brushes his teeth."),
]

bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=True)
chrf = CHRF(char_order=6, word_order=0, beta=2)
tokenizer = TreebankWordTokenizer()

print("Turkish:", example["source_tr"])
print("Same model output:", translation)

for label, reference in references:
    bleu_score = bleu.sentence_score(translation, [reference]).score
    chrf_score = chrf.sentence_score(translation, [reference]).score
    meteor_score = 100 * single_meteor_score(
        tokenizer.tokenize(reference),
        tokenizer.tokenize(translation),
    )
    print(f"\n{label}: {reference}")
    print(f"BLEU={bleu_score:.2f} | METEOR={meteor_score:.2f} | chrF={chrf_score:.2f}")