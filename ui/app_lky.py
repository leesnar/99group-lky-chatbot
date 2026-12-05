"""Streamlit interface for the Lee Kuan Yew-inspired RAG chatbot."""

import sys
import traceback
from pathlib import Path

import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src import rag_lky


st.set_page_config(
    page_title="LKY-Inspired Chatbot",
    page_icon="📚",
    layout="centered",
)


def show_sources(chunks):
    with st.expander("Lihat sumber yang ditemukan"):
        st.caption(
            "Daftar ini menunjukkan potongan yang diambil oleh "
            "retrieval. Kesesuaian setiap sitasi tetap perlu diperiksa."
        )

        for chunk in chunks:
            metadata = chunk.get("metadata") or {}

            number = chunk.get("number", "?")
            title = metadata.get("title", "Tanpa judul")
            source_id = metadata.get("source_id", "-")
            date = metadata.get("date", "-")
            page = metadata.get("page", "-")
            url = metadata.get("source_url", "")

            st.markdown(f"**[{number}] {title}**")
            st.caption(
                f"ID: {source_id} | Tanggal: {date} | "
                f"Halaman PDF: {page}"
            )

            if url:
                st.write(url)

            # Menampilkan potongan memudahkan pemeriksaan sitasi.
            # Pastikan penggunaan dan penayangannya sesuai izin sumber.
            st.text(chunk.get("text", ""))

            st.divider()


st.title("📚 What Would Lee Kuan Yew Do?")

st.info(
    "Ini adalah simulasi AI yang terinspirasi oleh Lee Kuan Yew, "
    "bukan Lee Kuan Yew yang sebenarnya. Jawaban didasarkan pada "
    "korpus sumber historis yang tersedia dan dapat mengandung kesalahan."
)

st.caption(
    "Pertanyaan dan potongan sumber yang ditemukan dikirim ke Gemini "
    "untuk menghasilkan jawaban."
)

with st.sidebar:
    st.header("Tentang chatbot")

    st.write(
        "Alur: pertanyaan → pencarian Chroma → Gemini → "
        "jawaban dan rujukan."
    )

    st.write("Contoh pertanyaan:")

    st.code(
        "What did Lee Kuan Yew say about education?"
    )

    st.code(
        "What did Lee Kuan Yew say about Singapore's independence?"
    )

    st.caption(
        "Setiap pertanyaan diproses sendiri; riwayat di layar "
        "belum dikirim sebagai konteks ke model."
    )

    if st.button("Hapus percakapan"):
        st.session_state.messages = []
        st.rerun()


if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            show_sources(message.get("chunks", []))


question = st.chat_input(
    "Ajukan pertanyaan tentang pemikiran Lee Kuan Yew"
)

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question,
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Mencari sumber dan menyusun jawaban..."):
                result = rag_lky.ask(question)

            st.markdown(result["answer"])
            show_sources(result["chunks"])

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "chunks": result["chunks"],
            })

        except Exception:
            # Detail hanya tampil di terminal lokal.
            traceback.print_exc()

            st.error(
                "Jawaban belum bisa dibuat. Periksa terminal VS Code "
                "untuk melihat detail error, lalu coba lagi."
            )