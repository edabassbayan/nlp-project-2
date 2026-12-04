import argparse
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

project_folder = Path(__file__).resolve().parent
model = "phi3:latest"
temperatures = ("0.1", "0.7", "1.2")
output_columns = [
    "id", "temperature", "source_tr", "reference_en", "translation"
]


def translate(source, temperature):
    prompt = (
        "Translate the Turkish sentence into English. "
        "Preserve its meaning. Return only the English translation.\n\n"
        f"Turkish: {source}\n"
        "English:"
    )

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": float(temperature),
            "seed": 42,
            "num_ctx": 2048,
            "num_predict": 128,
        },
    }

    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request, timeout=180) as response:
        result = json.load(response)

    return result["response"].strip()


def save_results(path, results):
    # Write a complete copy before replacing the previous results.
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=output_columns)
        writer.writeheader()
        writer.writerows(results)

    temporary_path.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    data_path = project_folder / "test_pairs.csv"

    with data_path.open(encoding="utf-8-sig", newline="") as file:
        pairs = list(csv.DictReader(file))

    if args.smoke_test:
        pairs = pairs[:3]
        output_path = project_folder / "smoke_results.csv"
    else:
        if len(pairs) < 100:
            raise ValueError("The main experiment needs at least 100 pairs.")
        output_path = project_folder / "results.csv"

    results = []
    if output_path.exists():
        with output_path.open(encoding="utf-8-sig", newline="") as file:
            results = list(csv.DictReader(file))

    completed = {(row["id"], row["temperature"]) for row in results}
    total = len(pairs) * len(temperatures)
    print(f"Saved translations at start: {len(completed)}/{total}", flush=True)

    for temperature in temperatures:
        for pair in pairs:
            key = (pair["id"], temperature)
            if key in completed:
                continue

            print(f"Running ID {pair['id']} at {temperature}...", flush=True)
            translation = translate(pair["source_tr"], temperature)

            results.append({
                "id": pair["id"],
                "temperature": temperature,
                "source_tr": pair["source_tr"],
                "reference_en": pair["reference_en"],
                "translation": translation,
            })

            save_results(output_path, results)
            completed.add(key)
            print(f"Saved {len(completed)}/{total}: {translation}", flush=True)

    print(f"Done. Results saved to {output_path.name}.")


if __name__ == "__main__":
    main()