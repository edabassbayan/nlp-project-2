import csv
import random
from io import TextIOWrapper
from pathlib import Path
from zipfile import ZipFile

project_folder = Path(__file__).resolve().parent
zip_path = project_folder / "tur-eng.zip"
csv_path = project_folder / "test_pairs.csv"

sample_size = 100
selection_seed = 42

# Keep one English reference per Turkish source sentence.
pairs_by_source = {}

with ZipFile(zip_path) as archive:
    with archive.open("tur.txt") as raw_file:
        with TextIOWrapper(raw_file, encoding="utf-8-sig") as text_file:
            reader = csv.reader(text_file, delimiter="\t")

            for row in reader:
                if len(row) < 2:
                    continue

                reference = row[0].strip()
                source = row[1].strip()
                attribution = row[2].strip() if len(row) > 2 else ""

                if source and reference:
                    source_key = source.casefold()
                    pairs_by_source.setdefault(
                        source_key, (source, reference, attribution)
                    )

if len(pairs_by_source) < sample_size:
    raise ValueError("The archive contains fewer than 100 usable pairs.")

random_generator = random.Random(selection_seed)
selected_pairs = random_generator.sample(
    list(pairs_by_source.values()), sample_size
)

with csv_path.open("w", encoding="utf-8-sig", newline="") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(["id", "source_tr", "reference_en", "attribution"])

    for pair_id, (source, reference, attribution) in enumerate(
        selected_pairs, start=1
    ):
        writer.writerow([pair_id, source, reference, attribution])

print(f"Saved {len(selected_pairs)} pairs to {csv_path.name}.")

for source, reference, _ in selected_pairs[:3]:
    print(f"\nTurkish: {source}")
    print(f"English: {reference}")