"""Génération du jeu de données du TP5 (données fictives, créées pour le TP).

- 2 manuels techniques PDF (imprimante PX-200, scanner SC-50) contenant du texte ET des
  figures (pictogrammes des voyants), pour alimenter le RAG multimodal ;
- une "photo" de l'écran de l'imprimante (`img_px200_01`) prise par le client ;
- le registre des garanties (lecture seule) interrogé par l'agent garantie.

Usage : uv run python -m tp5.donnees
"""

from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFilter

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DONNEES = RACINE / "donnees"
DOSSIER_MANUELS = DOSSIER_DONNEES / "manuels"
DOSSIER_PHOTOS = DOSSIER_DONNEES / "photos"
FICHIER_GARANTIES = DOSSIER_DONNEES / "registre_garanties.json"

ORANGE = (245, 140, 20)
ROUGE = (210, 35, 35)
BLEU = (30, 100, 210)
VERT = (40, 160, 70)
NOIR = (25, 25, 25)


# --------------------------------------------------------------------------- pictogrammes
def _fond(couleur_voyant: tuple[int, int, int]) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (400, 400), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((20, 20, 380, 380), radius=40, outline=NOIR, width=10)
    d.ellipse((310, 40, 360, 90), fill=couleur_voyant, outline=NOIR, width=4)  # voyant
    return img, d


def picto_bourrage() -> Image.Image:
    img, d = _fond(ORANGE)
    d.polygon([(110, 110), (250, 110), (290, 150), (290, 310), (110, 310)], outline=NOIR, width=10)
    for y in (170, 210, 250):
        d.line((140, y, 260, y), fill=NOIR, width=6)
    d.line((90, 300, 310, 120), fill=ROUGE, width=18)  # feuille barrée/froissée
    d.line((90, 120, 310, 300), fill=ROUGE, width=18)
    return img


def picto_encre() -> Image.Image:
    img, d = _fond(ORANGE)
    d.polygon([(200, 90), (120, 230), (280, 230)], fill=BLEU)
    d.ellipse((120, 170, 280, 330), fill=BLEU)
    d.rectangle((150, 250, 250, 270), fill=(255, 255, 255))
    return img


def picto_surchauffe() -> Image.Image:
    img, d = _fond(ROUGE)
    d.rounded_rectangle((175, 80, 225, 260), radius=25, outline=NOIR, width=10)
    d.ellipse((145, 240, 255, 350), fill=ROUGE, outline=NOIR, width=10)
    d.rectangle((190, 150, 210, 260), fill=ROUGE)
    for y in (110, 150, 190):
        d.line((235, y, 270, y), fill=NOIR, width=6)
    return img


def picto_wifi() -> Image.Image:
    img, d = _fond(BLEU)
    for r in (150, 105, 60):
        d.arc((200 - r, 300 - r, 200 + r, 300 + r), start=225, end=315, fill=NOIR, width=18)
    d.ellipse((185, 285, 215, 315), fill=NOIR)
    return img


def picto_capot() -> Image.Image:
    img, d = _fond(ORANGE)
    d.rectangle((90, 200, 310, 320), outline=NOIR, width=10)
    d.polygon([(90, 200), (150, 90), (360, 90), (310, 200)], outline=NOIR, width=10)
    d.line((200, 120, 200, 170), fill=ROUGE, width=12)
    return img


def picto_pret() -> Image.Image:
    img, d = _fond(VERT)
    d.line((110, 210, 180, 290), fill=VERT, width=26)
    d.line((180, 290, 300, 120), fill=VERT, width=26)
    return img


def picto_lampe() -> Image.Image:
    img, d = _fond(ORANGE)
    d.ellipse((130, 90, 270, 230), outline=NOIR, width=10)
    d.rectangle((165, 230, 235, 300), outline=NOIR, width=10)
    for a in range(0, 360, 45):
        x, y = 200 + 110 * math.cos(math.radians(a)), 160 + 110 * math.sin(math.radians(a))
        if y < 230:
            d.line((200 + 85 * math.cos(math.radians(a)), 160 + 85 * math.sin(math.radians(a)), x, y), fill=NOIR, width=6)
    return img


def picto_vitre() -> Image.Image:
    img, d = _fond(ORANGE)
    d.rectangle((80, 140, 320, 300), outline=NOIR, width=10)
    for x in (130, 190, 250):
        d.ellipse((x, 190, x + 30, 220), fill=(120, 120, 120))
    return img


# --------------------------------------------------------------------------- contenu des manuels
MANUELS = [
    {
        "fichier": "manuel_PX-200.pdf",
        "titre": "Imprimante PX-200 - Manuel de dépannage (v2.1)",
        "intro": (
            "L'imprimante PX-200 est une imprimante jet d'encre professionnelle. Le panneau de contrôle "
            "comporte un écran LCD qui affiche un pictogramme et un voyant d'état. Un voyant vert fixe "
            "indique que l'appareil est prêt. Un voyant orange clignotant signale une intervention "
            "utilisateur nécessaire ; un voyant rouge signale une erreur matérielle."
        ),
        "figures": [
            ("Pictogramme Bourrage papier", picto_bourrage,
             "Voyant ORANGE CLIGNOTANT + feuille barrée : bourrage papier (code E-01). "
             "Procédure : 1) éteindre l'imprimante ; 2) ouvrir le capot arrière ; 3) retirer la feuille "
             "coincée en tirant doucement dans le sens du papier ; 4) vérifier qu'aucun morceau ne reste "
             "dans le rouleau d'entraînement ; 5) refermer le capot et rallumer. Si le voyant continue de "
             "clignoter, contacter le support."),
            ("Pictogramme Niveau d'encre bas", picto_encre,
             "Voyant ORANGE FIXE + goutte : niveau d'encre bas (code E-02). Remplacer la cartouche "
             "indiquée à l'écran (référence CART-PX200-C/M/Y/K). L'impression reste possible environ 50 pages."),
            ("Pictogramme Surchauffe", picto_surchauffe,
             "Voyant ROUGE CLIGNOTANT + thermomètre : surchauffe de la tête d'impression (code E-07). "
             "Éteindre l'appareil, le laisser refroidir 30 minutes, vérifier que les grilles d'aération "
             "ne sont pas obstruées. Si l'erreur persiste après refroidissement, une intervention SAV est requise."),
            ("Pictogramme Connexion Wi-Fi", picto_wifi,
             "Voyant BLEU CLIGNOTANT + ondes : recherche de réseau Wi-Fi (code W-01). Maintenir le bouton "
             "Wi-Fi 3 secondes pour relancer l'appairage WPS."),
            ("Pictogramme Capot ouvert", picto_capot,
             "Voyant ORANGE FIXE + capot : capot avant ouvert (code E-04). Refermer le capot jusqu'au clic."),
            ("Pictogramme Prête", picto_pret,
             "Voyant VERT FIXE + coche : imprimante prête. Aucune action n'est nécessaire."),
        ],
        "annexe": (
            "Garantie : la PX-200 est couverte 24 mois pièces et main-d'oeuvre à compter de la date d'achat. "
            "Les dommages dus à des cartouches non officielles ne sont pas couverts. "
            "Maintenance préventive : nettoyer les têtes d'impression tous les 3 mois via le menu Entretien."
        ),
    },
    {
        "fichier": "manuel_SC-50.pdf",
        "titre": "Scanner SC-50 - Guide de l'utilisateur (v1.3)",
        "intro": (
            "Le scanner SC-50 est un scanner à plat A4 avec chargeur automatique. Son voyant d'état "
            "change de couleur selon l'état de l'appareil."
        ),
        "figures": [
            ("Pictogramme Lampe en préchauffage", picto_lampe,
             "Voyant ORANGE CLIGNOTANT + ampoule : préchauffage de la lampe du scanner (code S-03). "
             "Attendre 60 secondes ; si le clignotement persiste, la lampe doit être remplacée."),
            ("Pictogramme Vitre sale", picto_vitre,
             "Voyant ORANGE FIXE + vitre tachée : vitre d'exposition sale (code S-05). Nettoyer la vitre "
             "avec un chiffon doux non pelucheux légèrement humide."),
        ],
        "annexe": "Garantie : le SC-50 est couvert 12 mois à compter de la date d'achat.",
    },
]

GARANTIES = [
    {"numero_serie": "PX200-0042", "modele": "PX-200", "client": "Client A", "date_achat": "2025-06-15", "duree_mois": 24},
    {"numero_serie": "PX200-0017", "modele": "PX-200", "client": "Client B", "date_achat": "2023-02-01", "duree_mois": 24},
    {"numero_serie": "PX200-0099", "modele": "PX-200", "client": "Client C", "date_achat": "2024-12-20", "duree_mois": 24},
    {"numero_serie": "SC50-0007", "modele": "SC-50", "client": "Client D", "date_achat": "2026-03-10", "duree_mois": 12},
    {"numero_serie": "SC50-0011", "modele": "SC-50", "client": "Client E", "date_achat": "2024-01-05", "duree_mois": 12},
]


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def generer_manuel(spec: dict) -> Path:
    doc = fitz.open()
    largeur, hauteur = fitz.paper_size("a4")

    page = doc.new_page(width=largeur, height=hauteur)
    page.insert_textbox(fitz.Rect(50, 60, largeur - 50, 120), spec["titre"], fontsize=18, fontname="helv")
    page.insert_textbox(fitz.Rect(50, 140, largeur - 50, hauteur - 60), spec["intro"], fontsize=11, fontname="helv")

    for numero, (titre, dessin, description) in enumerate(spec["figures"], start=1):
        page = doc.new_page(width=largeur, height=hauteur)
        page.insert_textbox(fitz.Rect(50, 50, largeur - 50, 80), f"Figure {numero} - {titre}", fontsize=14, fontname="helv")
        page.insert_image(fitz.Rect(180, 90, 420, 330), stream=_png(dessin()))
        page.insert_textbox(fitz.Rect(50, 350, largeur - 50, hauteur - 60), description, fontsize=11, fontname="helv")

    page = doc.new_page(width=largeur, height=hauteur)
    page.insert_textbox(fitz.Rect(50, 60, largeur - 50, hauteur - 60), "Annexe - " + spec["annexe"], fontsize=11, fontname="helv")

    chemin = DOSSIER_MANUELS / spec["fichier"]
    doc.save(chemin)
    doc.close()
    return chemin


def generer_photo_client() -> Path:
    """Simule la photo prise au smartphone de l'écran LCD (pictogramme bourrage papier)."""
    random.seed(7)
    picto = picto_bourrage().resize((300, 300))
    photo = Image.new("RGB", (640, 480), (70, 72, 78))  # boîtier de l'imprimante
    ecran = Image.new("RGB", (380, 360), (205, 215, 200))  # écran LCD légèrement verdâtre
    ecran.paste(picto, (40, 30))
    photo.paste(ecran, (130, 60))
    photo = photo.rotate(6, resample=Image.BICUBIC, fillcolor=(70, 72, 78))
    photo = photo.filter(ImageFilter.GaussianBlur(1.2))
    pixels = photo.load()
    for _ in range(12000):  # bruit de capteur
        x, y = random.randrange(640), random.randrange(480)
        r, g, b = pixels[x, y]
        n = random.randint(-25, 25)
        pixels[x, y] = (max(0, min(255, r + n)), max(0, min(255, g + n)), max(0, min(255, b + n)))
    chemin = DOSSIER_PHOTOS / "img_px200_01.jpg"
    photo.save(chemin, quality=85)
    return chemin


def main() -> None:
    for dossier in (DOSSIER_MANUELS, DOSSIER_PHOTOS):
        dossier.mkdir(parents=True, exist_ok=True)
    for spec in MANUELS:
        print("Manuel généré :", generer_manuel(spec).relative_to(RACINE))
    print("Photo client  :", generer_photo_client().relative_to(RACINE))
    FICHIER_GARANTIES.write_text(json.dumps(GARANTIES, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Registre      :", FICHIER_GARANTIES.relative_to(RACINE))


if __name__ == "__main__":
    main()
