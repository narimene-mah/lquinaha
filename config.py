"""Configuration, palette et référentiels (catégories, couleurs, lieux d'Oran)."""
from pathlib import Path

BASE = Path(__file__).parent.resolve()
DATA_DIR, MODEL_DIR = BASE / "data", BASE / "models"
IMG_DIR = DATA_DIR / "images"
DB_PATH = DATA_DIR / "lostfound.db"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
REPORT_PATH = MODEL_DIR / "report.json"
for _d in (DATA_DIR, MODEL_DIR, IMG_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def abs_path(rel):
    p = Path(rel)
    return p if p.is_absolute() else BASE / p


def rel_path(p):
    try:
        return str(Path(p).resolve().relative_to(BASE))
    except ValueError:
        return str(p)


PALETTE = {
    "orchid": "#cdb4db", "petal": "#ffc8dd", "blush": "#ffafcc",
    "icy": "#bde0fe", "sky": "#a2d2ff", "ink": "#3b2a50",
}

# canonique -> (français, arabe, darija translittérée, anglais)
COLOR_WORDS = {
    "noir": ("noir", "أسود", "kahla", "black", "khal", "كحل", "noire"),
    "blanc": ("blanc", "أبيض", "bida", "white", "byad", "بيض", "blanche"),
    "rouge": ("rouge", "أحمر", "hamra", "red", "hmar", "حمر"),
    "bleu": ("bleu", "أزرق", "zarga", "blue", "zraq", "زرق", "bleue"),
    "vert": ("vert", "أخضر", "khadra", "green", "khdar", "خضر", "verte"),
    "gris": ("gris", "رمادي", "rsasi", "gray", "grise", "grey"),
    "marron": ("marron", "بني", "qahwi", "brown", "maron", "قهوي"),
    "jaune": ("jaune", "أصفر", "sfra", "yellow", "sfar", "صفر"),
    "rose": ("rose", "وردي", "wardi", "pink", "غوز", "roz"),
}
COLORS = list(COLOR_WORDS)
COLOR_RGB = {
    "noir": (30, 30, 35), "blanc": (240, 240, 240), "rouge": (200, 40, 50),
    "bleu": (50, 90, 200), "vert": (50, 160, 90), "gris": (140, 140, 145),
    "marron": (120, 75, 45), "jaune": (235, 200, 50), "rose": (240, 140, 180),
}

# nom d'affichage -> mots-clés (normalisés) qui permettent de le reconnaître dans un message
PLACES = {
    "Université Oran 1": ["universite", "fac", "oran 1", "جامعة"],
    "USTO-MB": ["usto"],
    "Bibliothèque universitaire": ["bibliotheque", "biblio", "مكتبة"],
    "Cafétéria": ["cafeteria", "cafet", "كافيتريا"],
    "Tramway d'Oran": ["tram", "tramway", "ترامواي"],
    "Gare d'Oran": ["gare", "train", "محطة"],
    "Place du 1er Novembre": ["1er novembre", "place du 1er", "ساحة اول نوفمبر"],
    "Centre commercial Ibn Batouta": ["ibn batouta", "batouta", "centre commercial"],
    "Plage Les Andalouses": ["andalouses", "plage", "شاطئ"],
    "Arrêt de bus Es Sénia": ["es senia", "senia", "bus", "حافلة"],
    "Résidence universitaire": ["residence", "cite u", "حي جامعي"],
    "Aéroport Ahmed Ben Bella": ["aeroport", "مطار"],
    "Front de mer (Corniche)": ["corniche", "front de mer"],
}

# names = (français, arabe, darija)
CATEGORIES = {
    "portefeuille": dict(
        emoji="👛", names=("portefeuille", "محفظة", "portefeuille"),
        aliases=["portefeuille", "porte monnaie", "porte-monnaie", "wallet", "محفظة", "mahfadha", "bztam", "بزطام", "porte feuille"],
        brands=["Fossil", "Lacoste", "Tommy Hilfiger", "Quiksilver", "Decathlon"],
        materials=["cuir", "tissu", "simili cuir", "plastique"],
        details=["contient une carte d'identité et deux cartes bancaires",
                 "contient des billets et un ticket de tramway",
                 "contient une photo de famille et une carte de visite",
                 "contient une carte chifa et un permis de conduire",
                 "compartiment zippé avec des pièces de monnaie"],
        ask="Que contenait le portefeuille (cartes, argent, papiers) ou quel signe distinctif a-t-il ?",
        verify=["Que contenait exactement le portefeuille (cartes, papiers, argent) ?",
                "Y a-t-il un compartiment ou un signe particulier à l'intérieur ?"]),
    "téléphone": dict(
        emoji="📱", names=("téléphone", "هاتف", "portable"),
        aliases=["telephone", "tel", "portable", "phone", "smartphone", "iphone", "هاتف", "تيليفون", "تلفون", "bortabl", "tilifon", "mobile"],
        brands=["Samsung", "iPhone", "Huawei", "Xiaomi", "Oppo", "Realme"],
        materials=["plastique", "verre", "métal"],
        details=["coque transparente avec un autocollant étoile", "écran fissuré en bas à gauche",
                 "fond d'écran bleu avec une photo de chat", "coque noire avec porte-carte",
                 "protège-écran avec un coin cassé"],
        ask="Quels signes distinctifs a-t-il (coque, fond d'écran, fissure, autocollant) ?",
        verify=["Comment est la coque ou la protection du téléphone ?",
                "Quel signe distinctif (fissure, fond d'écran, autocollant) le reconnaît ?"]),
    "clés": dict(
        emoji="🔑", names=("clés", "مفاتيح", "les clés"),
        aliases=["cles", "cle", "clef", "clefs", "keys", "trousseau", "مفاتيح", "مفتاح", "swart", "سوارت", "ساروت"],
        brands=["Renault", "Peugeot", "Hyundai", "Toyota", "Dacia", "Citroën"],
        materials=["métal", "plastique"],
        details=["trois clés et un porte-clé en forme de cœur", "deux clés de voiture et une clé de portail",
                 "porte-clé rouge avec la lettre S", "clé de voiture avec télécommande",
                 "petit cadenas et deux clés"],
        ask="Combien de clés y a-t-il et quel porte-clé ou signe distinctif ?",
        verify=["Combien de clés y a-t-il sur le trousseau ?", "Quel porte-clé ou accessoire est attaché ?"]),
    "sac": dict(
        emoji="🎒", names=("sac", "حقيبة", "sac"),
        aliases=["sac", "sac a dos", "cartable", "backpack", "bag", "حقيبة", "شنطة", "صاك", "كارتابل", "sak", "cartab"],
        brands=["Adidas", "Nike", "Puma", "Eastpak", "Decathlon"],
        materials=["tissu", "nylon", "cuir"],
        details=["contient un cahier et une trousse", "fermeture éclair cassée sur la poche avant",
                 "badge brodé sur la sangle", "contient une bouteille d'eau et un livre de chimie",
                 "porte-clé panda accroché à la fermeture"],
        ask="Que contenait le sac et quel signe distinctif a-t-il ?",
        verify=["Que contenait le sac ?", "Y a-t-il un accessoire ou un défaut visible sur le sac ?"]),
    "carte étudiant": dict(
        emoji="🪪", names=("carte étudiant", "بطاقة الطالب", "carte étudiant"),
        aliases=["carte etudiant", "carte d etudiant", "carte universitaire", "student card", "carte de l etudiant", "بطاقة الطالب", "كارط", "بطاقة", "carte"],
        brands=[],
        materials=["plastique", "papier"],
        details=["porte-carte bleu avec photo", "carte de la faculté des sciences",
                 "carte avec un coin plié", "étui transparent avec ticket de bus",
                 "carte accompagnée d'une carte de transport"],
        ask="Dans quelle faculté et avec quel étui ou accessoire ?",
        verify=["De quelle faculté est la carte ?", "La carte est-elle dans un étui ou avec un autre document ?"]),
    "ordinateur": dict(
        emoji="💻", names=("ordinateur", "حاسوب", "pc"),
        aliases=["ordinateur", "pc", "pc portable", "laptop", "ordi", "computer", "حاسوب", "كمبيوتر", "بيسي", "لابتوب", "bisi", "macbook"],
        brands=["HP", "Lenovo", "Dell", "Asus", "Acer", "Apple"],
        materials=["plastique", "aluminium"],
        details=["autocollant GitHub sur le capot", "housse grise avec chargeur",
                 "écran rayé et touche A manquante", "autocollant drapeau algérien",
                 "souris sans fil dans la housse"],
        ask="Quels autocollants, housse ou défauts le distinguent ?",
        verify=["Quel autocollant, housse ou accessoire l'accompagne ?", "Quel défaut visible possède-t-il ?"]),
    "lunettes": dict(
        emoji="👓", names=("lunettes", "نظارات", "lunettes"),
        aliases=["lunettes", "lunette", "glasses", "نظارات", "نضارة", "نضاضر", "ndader"],
        brands=["Ray-Ban", "Oakley", "Polaroid", "Guess"],
        materials=["plastique", "métal"],
        details=["étui rigide noir", "verres solaires avec branche cassée", "monture dorée avec chaînette",
                 "étui en tissu avec le nom d'un opticien", "lunettes de vue avec verres épais"],
        ask="Lunettes de vue ou de soleil, et quel étui ou défaut ?",
        verify=["S'agit-il de lunettes de vue ou de soleil ?", "Quel étui ou défaut les caractérise ?"]),
    "écouteurs": dict(
        emoji="🎧", names=("écouteurs", "سماعات", "écouteurs"),
        aliases=["ecouteurs", "ecouteur", "airpods", "casque", "earbuds", "سماعات", "كاسك", "kask", "kit"],
        brands=["JBL", "Samsung", "Apple", "Xiaomi", "Sony"],
        materials=["plastique"],
        details=["boîtier blanc avec rayure", "oreillette gauche seulement", "étui bleu avec un autocollant",
                 "câble enroulé avec une pochette", "boîtier avec porte-clé nounours"],
        ask="Quel boîtier ou accessoire les accompagne ?",
        verify=["Comment est le boîtier ou l'étui ?", "Manque-t-il un élément (oreillette, câble) ?"]),
}
