"""Indexation multimodale des manuels (PyMuPDF + CLIP + ChromaDB), reprise du pipeline du TP3.

Chaque page est découpée en chunks de texte ; chaque figure est extraite et associée à la
légende/description de sa page. Textes et images sont encodés dans l'espace latent commun
CLIP (512 dimensions, normalisé L2) puis stockés dans une collection ChromaDB persistante.

Usage : uv run python -m tp5.indexation
"""

from __future__ import annotations

from functools import lru_cache

import pymupdf
import torch
from PIL import Image

from tp5.config import CHEMIN_CHROMA, CLIP_MODEL_NAME, CLIP_PRETRAINED, DOSSIER_FIGURES, DOSSIER_MANUELS

NOM_COLLECTION = "manuels_multimodaux"


@lru_cache(maxsize=1)
def charger_clip():
    import open_clip

    modele, _, pretraitement = open_clip.create_model_and_transforms(CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
    modele.eval()
    tokeniseur = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    return modele, pretraitement, tokeniseur


@torch.no_grad()
def encoder_textes(textes: list[str]) -> list[list[float]]:
    modele, _, tokeniseur = charger_clip()
    vecteurs = modele.encode_text(tokeniseur(textes))
    vecteurs = vecteurs / vecteurs.norm(dim=-1, keepdim=True)
    return vecteurs.tolist()


@torch.no_grad()
def encoder_image(image: Image.Image) -> list[float]:
    modele, pretraitement, _ = charger_clip()
    tenseur = pretraitement(image.convert("RGB")).unsqueeze(0)
    vecteur = modele.encode_image(tenseur)
    vecteur = vecteur / vecteur.norm(dim=-1, keepdim=True)
    return vecteur[0].tolist()


def get_collection():
    import chromadb

    client = chromadb.PersistentClient(path=str(CHEMIN_CHROMA))
    return client.get_or_create_collection(NOM_COLLECTION, metadata={"hnsw:space": "cosine"})


def _chunks(texte: str, taille: int = 350) -> list[str]:
    """Découpe en morceaux de ~taille caractères sur les phrases (CLIP limite à 77 tokens)."""
    phrases = [p.strip() for p in texte.replace("\n", " ").split(". ") if p.strip()]
    morceaux, courant = [], ""
    for phrase in phrases:
        if len(courant) + len(phrase) > taille and courant:
            morceaux.append(courant.strip())
            courant = ""
        courant += phrase + ". "
    if courant.strip():
        morceaux.append(courant.strip())
    return morceaux


def indexer() -> int:
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)
    collection = get_collection()
    if collection.count():
        collection.delete(ids=collection.get()["ids"])

    ids, embeddings, documents, metadonnees = [], [], [], []
    for pdf in sorted(DOSSIER_MANUELS.glob("*.pdf")):
        document = pymupdf.open(pdf)
        images_vues: set[int] = set()
        for page in document:
            numero = page.number + 1
            texte = page.get_text("text", sort=True).strip()
            morceaux = _chunks(texte)
            for i, morceau in enumerate(morceaux):
                ids.append(f"{pdf.stem}-p{numero}-t{i}")
                documents.append(morceau)
                metadonnees.append({"type": "texte", "source": pdf.name, "page": numero, "texte_page": texte})
            if morceaux:
                embeddings.extend(encoder_textes(morceaux))

            for img_info in page.get_images(full=True):
                xref = img_info[0]
                if xref in images_vues:
                    continue
                images_vues.add(xref)
                extrait = document.extract_image(xref)
                chemin = DOSSIER_FIGURES / f"{pdf.stem}_p{numero:03d}_x{xref}.{extrait['ext']}"
                chemin.write_bytes(extrait["image"])
                legende = texte.splitlines()[0] if texte else ""
                ids.append(f"{pdf.stem}-p{numero}-img{xref}")
                documents.append(legende)
                embeddings.append(encoder_image(Image.open(chemin)))
                metadonnees.append(
                    {"type": "image", "source": pdf.name, "page": numero, "chemin_image": str(chemin), "texte_page": texte}
                )
        document.close()

    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadonnees)
    return len(ids)


if __name__ == "__main__":
    n = indexer()
    print(f"{n} éléments (chunks de texte + figures) indexés dans ChromaDB ({CHEMIN_CHROMA.name}/{NOM_COLLECTION}).")
