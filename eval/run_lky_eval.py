"""Run one LKY evaluation case at a time and save the actual output."""

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import rag_lky


CASES_FILE = ROOT_DIR / "eval" / "lky_cases.json"
RESULTS_DIR = ROOT_DIR / "eval" / "results" / "lky"


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        required=True,
        help="Case ID, for example E01.",
    )

    args = parser.parse_args()

    cases = json.loads(
        CASES_FILE.read_text(encoding="utf-8-sig")
    )

    case = next(
        (
            item
            for item in cases
            if item["id"].upper() == args.case.upper()
        ),
        None,
    )

    if not case:
        raise ValueError(
            f"Kasus {args.case} tidak ditemukan di {CASES_FILE.name}."
        )

    print(f"Menjalankan {case['id']}: {case['question']}")

    try:
        output = rag_lky.ask(case["question"])

    except Exception as error:
        print("\nPermintaan tidak berhasil.")
        print("Jenis error:", type(error).__name__)
        print("Kode:", getattr(error, "code", "tidak tersedia"))
        print("Status:", getattr(error, "status", "tidak tersedia"))
        print("Tidak ada hasil sukses yang disimpan.")
        return

    answer = output["answer"]
    chunks = output["chunks"]

    citations = sorted({
        int(number)
        for number in re.findall(r"\[(\d+)\]", answer)
    })

    available_numbers = sorted({
        chunk["number"]
        for chunk in chunks
    })

    invalid_citations = [
        number
        for number in citations
        if number not in available_numbers
    ]

    result = {
        "executed_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "case": case,
        "answer": answer,
        "citations_detected": citations,
        "available_chunk_numbers": available_numbers,
        "invalid_citations": invalid_citations,
        "retrieved_chunks": chunks,
        "manual_review": "not_reviewed",
        "review_notes": "",
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output_file = RESULTS_DIR / f"{case['id']}.json"

    output_file.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== JAWABAN ===")
    print(answer)

    print("\nSitasi terdeteksi:", citations)
    print("Nomor sumber tersedia:", available_numbers)
    print("Nomor sitasi tidak tersedia:", invalid_citations)

    print("\nHasil disimpan:", output_file)
    print("Periksa jawaban terhadap sumber secara manual.")


if __name__ == "__main__":
    main()