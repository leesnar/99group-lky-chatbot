"""Build a separate Chroma index from locally prepared LKY sources.

Only manifest entries marked confirmed with a local_file are processed.
The status is a user-maintained record, not an automated rights check.
"""

import json
import uuid
from pathlib import Path

import chromadb
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


ROOT_DIR = Path(__file__).resolve().parent.parent

MANIFEST_FILE = ROOT_DIR / "data" / "lky_source_manifest.json"
RAW_DIR = (ROOT_DIR / "data" / "raw").resolve()

VECTORSTORE_DIR = ROOT_DIR / "vectorstore_lky"
COLLECTION_POINTER = VECTORSTORE_DIR / "current_collection.txt"


def read_document(file_path):
    """Return a list of (page_label, text) pairs."""

    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if text:
                pages.append((str(page_number), text))

        return pages

    if suffix == ".txt":
        text = file_path.read_text(
            encoding="utf-8-sig"
        ).strip()

        return [("n/a", text)] if text else []

    if suffix in {".html", ".htm"}:
        html = file_path.read_text(
            encoding="utf-8-sig"
        )

        soup = BeautifulSoup(html, "html.parser")

        for unwanted in soup(["script", "style"]):
            unwanted.decompose()

        text = soup.get_text(separator="\n", strip=True)

        return [("n/a", text)] if text else []

    raise ValueError(
        f"Format file belum didukung: {file_path.name}"
    )


def main():
    if not MANIFEST_FILE.is_file():
        raise FileNotFoundError(
            f"Manifest tidak ditemukan: {MANIFEST_FILE}"
        )

    sources = json.loads(
        MANIFEST_FILE.read_text(encoding="utf-8-sig")
    )

    if not isinstance(sources, list):
        raise ValueError("Manifest harus berisi array JSON.")

    selected = [
        source
        for source in sources
        if source.get("rights_status") == "confirmed"
        and source.get("local_file")
    ]

    print(f"Jumlah kandidat di manifest: {len(sources)}")
    print(f"Jumlah sumber yang dipilih: {len(selected)}")

    if not selected:
        print(
            "\nBelum ada sumber dengan rights_status='confirmed' "
            "dan local_file terisi."
        )
        print("Tidak ada indeks LKY yang dibuat.")
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_ids = []
    all_documents = []
    all_metadatas = []
    seen_source_ids = set()

    for source in selected:
        source_id = str(source.get("source_id", "")).strip()
        title = str(source.get("title", "")).strip()
        date = str(source.get("date") or "")
        source_url = (
            source.get("record_url")
            or source.get("document_url")
            or ""
        )

        if not source_id or not title:
            raise ValueError(
                "Setiap sumber yang dipilih harus memiliki "
                "source_id dan title."
            )

        if source_id in seen_source_ids:
            raise ValueError(
                f"source_id duplikat: {source_id}"
            )

        seen_source_ids.add(source_id)

        file_path = (
            ROOT_DIR / source["local_file"]
        ).resolve()

        # Hanya membaca file dari data/raw.
        if not file_path.is_relative_to(RAW_DIR):
            raise ValueError(
                f"File {source_id} harus berada di data/raw."
            )

        if not file_path.is_file():
            raise FileNotFoundError(
                f"File untuk {source_id} tidak ditemukan: "
                f"{file_path}"
            )

        pages = read_document(file_path)

        if not pages:
            raise ValueError(
                f"Tidak ada teks terbaca dari {file_path.name}. "
                "Jika PDF berupa scan, periksa apakah perlu OCR."
            )

        source_chunk_count = 0

        for page_label, page_text in pages:
            chunks = splitter.split_text(page_text)

            for chunk_index, chunk in enumerate(chunks, start=1):
                chunk_id = (
                    f"{source_id}-page-{page_label}-"
                    f"chunk-{chunk_index}"
                )

                all_ids.append(chunk_id)
                all_documents.append(chunk)

                all_metadatas.append({
                    "source_id": source_id,
                    "title": title,
                    "date": date,
                    "source_url": str(source_url),
                    "page": page_label,
                    "chunk_number": chunk_index,
                    "file_name": file_path.name,
                })

                source_chunk_count += 1

        print(
            f"- {source_id}: {file_path.name} "
            f"→ {source_chunk_count} chunk"
        )

    if not all_documents:
        raise ValueError("Tidak ada chunk yang berhasil dibuat.")

    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(VECTORSTORE_DIR)
    )

    # Setiap run membuat collection baru agar chunk lama tidak
    # tercampur dengan hasil ingestion baru.
    collection_name = f"lky_{uuid.uuid4().hex[:12]}"

    collection = client.create_collection(
        name=collection_name
    )

    # Simpan dalam batch agar lebih aman untuk dokumen lebih panjang.
    batch_size = 64

    for start in range(0, len(all_ids), batch_size):
        end = start + batch_size

        collection.add(
            ids=all_ids[start:end],
            documents=all_documents[start:end],
            metadatas=all_metadatas[start:end],
        )

    # Pointer diperbarui hanya setelah semua batch berhasil.
    COLLECTION_POINTER.write_text(
        collection_name,
        encoding="utf-8",
    )

    print("\n=== INGESTION LKY SELESAI ===")
    print(f"Collection: {collection_name}")
    print(f"Jumlah sumber: {len(selected)}")
    print(f"Jumlah chunk: {len(all_documents)}")
    print(f"Indeks: {VECTORSTORE_DIR}")
    print(f"Pointer: {COLLECTION_POINTER}")


if __name__ == "__main__":
    main()