"""Search the fictional Chroma index created by ingest_demo.py."""

import argparse
from pathlib import Path

import chromadb


ROOT_DIR = Path(__file__).resolve().parent.parent
VECTORSTORE_DIR = ROOT_DIR / "vectorstore_dummy"
COLLECTION_NAME = "lky_fictional_demo"


def main():
    parser = argparse.ArgumentParser(
        description="Test retrieval against the fictional demo corpus."
    )

    parser.add_argument(
        "question",
        help="Question or search query for the fictional document.",
    )

    args = parser.parse_args()
    question = args.question.strip()

    if not question:
        raise ValueError("Pertanyaan tidak boleh kosong.")

    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            "Indeks dummy belum ada. Jalankan src/ingest_demo.py dahulu."
        )

    client = chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR)
    )

    # Memuat collection yang telah dibuat pada tahap ingestion.
    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    count = collection.count()

    if count == 0:
        raise ValueError(
            "Collection kosong. Jalankan ulang src/ingest_demo.py."
        )

    result = collection.query(
        query_texts=[question],
        n_results=min(3, count),
        include=["documents", "metadatas", "distances"],
    )

    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    print("\n=== HASIL RETRIEVAL DUMMY ===")
    print(f"Pertanyaan: {question}\n")

    for index, (document, metadata, distance) in enumerate(
        zip(documents, metadatas, distances),
        start=1,
    ):
        print(f"[Hasil {index}]")
        print(f"Sumber: {metadata.get('title', 'Tidak diketahui')}")
        print(f"ID sumber: {metadata.get('source_id', '-')}")
        print(f"Chunk: {metadata.get('chunk_number', '-')}")
        print(f"Distance: {distance:.4f}")
        print(f"Teks:\n{document}")
        print("-" * 60)

    print(
        "\nCatatan: hasil teratas tetap harus diperiksa. "
        "Retrieval saja tidak membuktikan jawaban didukung sumber."
    )


if __name__ == "__main__":
    main()