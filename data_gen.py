"""Générateur du dataset synthétique (tableau + images) et remplissage de la base SQLite.

Chaque « objet réel » produit une déclaration de perte et/ou de découverte avec du bruit réaliste :
erreurs de couleur, marque oubliée, lieu approximatif, descriptions en français / arabe / darija,
photos avec rotation, luminosité et fond différents.
"""
import random
import uuid
from datetime import date, timedelta

from PIL import Image, ImageDraw, ImageEnhance

import config
import db
from config import CATEGORIES, COLOR_RGB, COLOR_WORDS, COLORS, IMG_DIR, PLACES

PLACE_NAMES = list(PLACES)
TODAY = date.today()


def _drop_words(text, rng, p=0.25):
    kept = [w for w in text.split() if rng.random() > p]
    return " ".join(kept) if kept else text


def describe(cat, color, brand, material, lang, rng):
    fr, ar, dz = CATEGORIES[cat]["names"]
    cw = COLOR_WORDS[color]
    if lang == "ar":
        return f"{ar} {cw[1]}" + (f" ماركة {brand}" if brand else "")
    if lang == "dz":
        return f"{dz} {cw[2]}" + (f" ta3 {brand}" if brand else "") + (f" {material}" if material and rng.random() < 0.5 else "")
    return (f"{fr.capitalize()} {cw[0]}" + (f" de marque {brand}" if brand else "") + (f" en {material}" if material else "")
            + rng.choice(["", " en bon état", " assez usé", " plutôt petit", " plutôt grand"]))


def render(cat, color, obj_seed, aug, size=128):
    """Dessine l'objet : identité propre à l'objet (teinte, marque d'accent) + augmentation propre à la photo."""
    r = random.Random(obj_seed)
    base = tuple(max(0, min(255, v + r.randint(-14, 14))) for v in COLOR_RGB[color])
    dark = tuple(int(v * 0.6) for v in base)
    acc = tuple(r.randint(0, 255) for _ in range(3))
    ax, ay = r.uniform(0.3, 0.7), r.uniform(0.35, 0.65)
    bg = tuple(aug.randint(190, 250) for _ in range(3))
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    if cat == "portefeuille":
        d.rounded_rectangle((20, 38, 108, 92), 12, fill=base); d.line((20, 58, 108, 58), fill=dark, width=3)
    elif cat == "téléphone":
        d.rounded_rectangle((44, 14, 84, 114), 8, fill=base); d.rectangle((49, 24, 79, 100), fill=dark)
    elif cat == "clés":
        d.ellipse((24, 30, 64, 70), outline=base, width=8); d.rectangle((60, 46, 110, 54), fill=base)
        d.rectangle((96, 54, 102, 66), fill=base); d.rectangle((106, 54, 112, 62), fill=base)
    elif cat == "sac":
        d.arc((44, 22, 84, 70), 180, 360, fill=dark, width=6)
        d.polygon([(30, 50), (98, 50), (108, 112), (20, 112)], fill=base); d.rectangle((44, 80, 84, 104), fill=dark)
    elif cat == "carte étudiant":
        d.rounded_rectangle((16, 32, 112, 96), 6, fill=base); d.rectangle((24, 42, 48, 70), fill=dark)
        for y in (48, 58, 68):
            d.line((56, y, 100, y), fill=dark, width=3)
    elif cat == "ordinateur":
        d.rectangle((24, 26, 104, 80), fill=dark); d.rectangle((28, 30, 100, 76), fill=base)
        d.polygon([(14, 84), (114, 84), (104, 96), (24, 96)], fill=base)
    elif cat == "lunettes":
        d.ellipse((14, 44, 56, 82), outline=base, width=6); d.ellipse((72, 44, 114, 82), outline=base, width=6)
        d.line((56, 58, 72, 58), fill=base, width=5)
    else:  # écouteurs
        d.ellipse((28, 60, 52, 84), fill=base); d.ellipse((76, 60, 100, 84), fill=base)
        d.arc((28, 24, 100, 90), 200, 340, fill=dark, width=4)
    cx, cy = size * (0.3 + 0.4 * ax), size * (0.35 + 0.3 * ay)
    d.ellipse((cx - 5, cy - 5, cx + 5, cy + 5), fill=acc)
    img = img.rotate(aug.uniform(-18, 18), fillcolor=bg)
    return ImageEnhance.Brightness(img).enhance(aug.uniform(0.8, 1.2))


def new_object(rng):
    cat = rng.choice(list(CATEGORIES))
    c = CATEGORIES[cat]
    return dict(uid=uuid.uuid4().hex[:12], cat=cat, color=rng.choice(COLORS),
                brand=rng.choice(c["brands"]) if c["brands"] else "", material=rng.choice(c["materials"]),
                place=rng.choice(PLACE_NAMES), date=TODAY - timedelta(days=rng.randint(0, 90)),
                detail=rng.choice(c["details"]))


def make_report(obj, kind, rng):
    color = obj["color"]
    if rng.random() < (0.10 if kind == "lost" else 0.05):
        color = rng.choice([x for x in COLORS if x != color])
    brand = obj["brand"] if rng.random() > (0.25 if kind == "lost" else 0.20) else ""
    material = obj["material"] if rng.random() > 0.3 else ""
    place = obj["place"]
    if (kind == "lost" and rng.random() < 0.3) or (kind == "found" and rng.random() < 0.3):
        place = rng.choice(PLACE_NAMES)
    d = obj["date"] if kind == "lost" else min(TODAY, obj["date"] + timedelta(days=rng.randint(0, 5)))
    lang = rng.choices(["fr", "ar", "dz"], [0.7, 0.15, 0.15])[0]
    image_path = None
    if rng.random() < (0.9 if kind == "found" else 0.45):
        p = IMG_DIR / f"{kind}_{obj['uid']}.jpg"
        render(obj["cat"], obj["color"], obj["uid"], rng).save(p, quality=85)
        image_path = config.rel_path(p)
    return dict(kind=kind, category=obj["cat"], brand=brand, color=color, material=material, place=place,
                date=d.isoformat(), description=describe(obj["cat"], color, brand, material, lang, rng),
                details=obj["detail"] if kind == "found" else _drop_words(obj["detail"], rng),
                language=lang, image_path=image_path, object_uid=obj["uid"],
                reporter_alias=f"user_{rng.randint(1000, 9999)}")


def generate(n_both=450, n_lost_only=150, n_found_only=150, seed=7):
    rng = random.Random(seed)
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()
    for f in list(IMG_DIR.glob("*.jpg")) + list(config.DATA_DIR.glob("emb_*.pkl")):
        f.unlink()
    db.init_db()
    for i in range(n_both + n_lost_only + n_found_only):
        obj = new_object(rng)
        sides = ("lost", "found") if i < n_both else (("lost",) if i < n_both + n_lost_only else ("found",))
        for kind in sides:
            db.insert_report(**make_report(obj, kind, rng))
    return db.stats()


if __name__ == "__main__":
    print(generate())
