import json
from pathlib import Path

from llm import zero_shot, one_shot

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"

with open(
    PROJECT_ROOT / "data" / "paper_pairs.json",
    encoding="utf-8",
) as file:
    paper_pairs = json.load(file)

def save_output(result, pair_id, strategy):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        json.loads(result)
        extension = "json"
    except json.JSONDecodeError:
        extension = "txt"
        print(f"Warning: {pair_id} {strategy} returned invalid JSON.")

    path = OUTPUT_DIR / f"{pair_id}_{strategy}.{extension}"
    path.write_text(result, encoding="utf-8")

    print(f"Saved: {path.name}")


def main():
    for pair_id, pair in paper_pairs.items():
        print(f"\nRunning {pair_id}...")

        zero_result = zero_shot(pair)
        save_output(zero_result, pair_id, "zero_shot")

        one_result = one_shot(pair)
        save_output(one_result, pair_id, "one_shot")


if __name__ == "__main__":
    main()