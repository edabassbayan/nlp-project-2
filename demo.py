import csv
from pathlib import Path
from statistics import mean

from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.meteor_score import single_meteor_score
from sacrebleu.metrics import BLEU, CHRF

from run_experiment import translate


project_folder = Path(__file__).resolve().parent
demo_ids = {"1", "9", "43", "53", "92"}
demo_temperatures = ("0.1", "1.2")

new_sentences = [
    "Yeni sürümü yayımlamadan önce veritabanını yedekledik.",
    "Perşembe günkü otobüs yoğun kar yüzünden yarım saat gecikti.",
    "Dünkü toplantıda sonunda ağzından baklayı çıkardı.",
]


def show_saved_example():
    with (project_folder / "sentence_scores.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        for row in csv.DictReader(file):
            if row["id"] == "92" and row["temperature"] == "0.1":
                print("\n--- Example from the main experiment ---")
                print("Turkish:", row["source_tr"])
                print("Reference:", row["reference_en"])
                print("Translation:", row["translation"])
                print(
                    f"BLEU={row['sentence_bleu']} | "
                    f"METEOR={row['sentence_meteor']} | "
                    f"chrF={row['sentence_chrf']}"
                )
                return


def main():
    with (project_folder / "test_pairs.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        all_pairs = list(csv.DictReader(file))

    demo_pairs = [pair for pair in all_pairs if pair["id"] in demo_ids]
    if len(demo_pairs) != 5:
        raise SystemExit("The demo needs all five selected dataset IDs.")

    dataset_sources = {
        pair["source_tr"].strip().casefold() for pair in all_pairs
    }
    for sentence in new_sentences:
        if sentence.casefold() in dataset_sources:
            raise SystemExit(f"New sentence already in the evaluation set: {sentence}")

    references = [pair["reference_en"] for pair in demo_pairs]
    bleu = BLEU(tokenize="13a", smooth_method="exp", effective_order=False)
    chrf = CHRF(char_order=6, word_order=0, beta=2)
    tokenizer = TreebankWordTokenizer()

    for temperature in demo_temperatures:
        print(f"\n--- Five dataset sentences | temperature {temperature} ---")
        translations = []

        for pair in demo_pairs:
            print(f"\nID {pair['id']} | Turkish: {pair['source_tr']}", flush=True)
            translation = translate(pair["source_tr"], temperature)
            translations.append(translation)
            print("Reference:", pair["reference_en"])
            print("Live translation:", translation)

        bleu_score = bleu.corpus_score(translations, [references]).score
        chrf_score = chrf.corpus_score(translations, [references]).score
        meteor_score = 100 * mean(
            single_meteor_score(
                tokenizer.tokenize(reference),
                tokenizer.tokenize(translation),
            )
            for reference, translation in zip(references, translations)
        )

        print(
            f"\nLive scores for these five sentences: BLEU={bleu_score:.2f} | "
            f"METEOR={meteor_score:.2f} | chrF={chrf_score:.2f}"
        )

    show_saved_example()

    print("\n--- Three new sentences | temperature 0.1 ---")
    for sentence in new_sentences:
        print(f"\nTurkish: {sentence}", flush=True)
        print("Live translation:", translate(sentence, "0.1"))


if __name__ == "__main__":
    main()