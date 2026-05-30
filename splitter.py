from langchain_text_splitters import RecursiveCharacterTextSplitter
import re

# CLEANING FUNCTION

def clean_text(text):

    # Supprime les retours ligne multiples
    text = re.sub(r'\n+', ' ', text)
    # Supprime les espaces multiples
    text = re.sub(r'\s+', ' ', text)
    # Supprime les numéros de page isolés
    text = re.sub(r'\b\d+\b', ' ', text)
    # Supprime emails éventuels
    text = re.sub(
        r'\S+@\S+',
        ' ',
        text
    )

    # Supprime URLs
    text = re.sub(
        r'http\S+|www\S+',
        ' ',
        text
    )

    # Supprime caractères spéciaux inutiles
    text = re.sub(
        r'[_•■▪►◆]',
        ' ',
        text
    )

    # Supprime espaces restants
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


# =====================================================
# SPLITTING
# =====================================================

def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size=700,

        chunk_overlap=150,

        separators=[
            "\n\n",
            "\n",
            ".",
            " ",
            ""
        ]
    )

    chunks = text_splitter.split_documents(
        documents
    )

    # =================================================
    # CLEAN CHUNKS
    # =================================================

    cleaned_chunks = []

    for chunk in chunks:

        cleaned_text = clean_text(
            chunk.page_content
        )

        # Ignore chunks trop petits
        if len(cleaned_text) < 50:
            continue

        chunk.page_content = cleaned_text

        cleaned_chunks.append(chunk)

    return cleaned_chunks