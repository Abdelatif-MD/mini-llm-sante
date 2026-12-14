"""Étapes 1 et 2 : corpus, nettoyage, dédoublonnage, découpage, tokenizer."""
import json
import random
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from diseases import DISEASES

DATA = Path(__file__).parent / "data"
RAW = DATA / "wikipedia"
API = "https://fr.wikipedia.org/w/api.php"
VOCAB_SIZE = 4000
EXAMPLES_PER_DISEASE = 400
VAL_RATIO = 0.1


def fetch(title):
    """Texte brut d'un article Wikipédia (CC BY-SA 4.0), mis en cache."""
    path = RAW / (re.sub(r"\W+", "_", title) + ".txt")
    if path.exists():
        return path.read_text(encoding="utf-8")
    query = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": 1,
        "redirects": 1, "format": "json", "titles": title,
    })
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "tp-minillm-student/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                pages = json.load(response)["query"]["pages"]
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    text = next(iter(pages.values())).get("extract", "")
    path.write_text(text, encoding="utf-8")
    time.sleep(1)
    return text


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("’", "'").replace("\xa0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def clean_article(text, seen):
    """Retire titres, sections annexes, lignes courtes et doublons."""
    kept = []
    for line in text.split("\n"):
        line = normalize(line)
        if re.match(r"==\s*(Notes|Références|Voir aussi|Annexes|Bibliographie|Liens externes)", line):
            break
        if line.startswith("=") or "{\\displaystyle" in line or len(line) < 40 or line in seen:
            continue
        seen.add(line)
        kept.append(line)
    return kept


def format_example(symptoms, disease):
    return f"Symptômes : {', '.join(symptoms)}.\nMaladie : {disease}."


def make_examples(rng):
    """Combinaisons uniques : sous-ensembles de 2 à 5 symptômes, ordre aléatoire."""
    train, val = [], []
    for disease, (_, symptoms) in DISEASES.items():
        combos = {}
        for _ in range(EXAMPLES_PER_DISEASE * 5):
            chosen = rng.sample(symptoms, rng.randint(2, min(5, len(symptoms))))
            combos.setdefault(frozenset(chosen), []).append(chosen)
        keys = list(combos)
        rng.shuffle(keys)
        # La validation contient des ensembles de symptômes jamais vus à l'entraînement
        # (quel que soit l'ordre).
        n_val = max(1, int(len(keys) * VAL_RATIO))
        for key in keys[:n_val]:
            val.append(format_example(combos[key][0], disease))
        train_orders = []
        for key in keys[n_val:]:
            train_orders.extend({tuple(c) for c in combos[key]})
        train_orders.sort()
        rng.shuffle(train_orders)
        train.extend(format_example(c, disease) for c in train_orders[:EXAMPLES_PER_DISEASE])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def encode(tokenizer, documents):
    end = tokenizer.token_to_id("<eos>")
    ids = []
    for document in documents:
        ids.extend(tokenizer.encode(document).ids)
        ids.append(end)
    return np.array(ids, dtype=np.uint16)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    seen, paragraphs, sources = set(), [], []
    for _, (title, _symptoms) in DISEASES.items():
        lines = clean_article(fetch(title), seen)
        print(f"{title}: {len(lines)} paragraphes")
        if lines:
            paragraphs.extend(lines)
            sources.append(title)
    rng.shuffle(paragraphs)
    n_val = int(len(paragraphs) * VAL_RATIO)
    text_val, text_train = paragraphs[:n_val], paragraphs[n_val:]
    qa_train, qa_val = make_examples(rng)

    splits = {"text_train": text_train, "text_val": text_val, "qa_train": qa_train, "qa_val": qa_val}

    # Le tokenizer BPE est entraîné uniquement sur les données d'entraînement.
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE, special_tokens=["<pad>", "<unk>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    )
    tokenizer.train_from_iterator(text_train + qa_train, trainer)
    tokenizer.save(str(DATA / "tokenizer.json"))

    stats = {"vocab_size": tokenizer.get_vocab_size(), "articles": len(sources)}
    for name, documents in splits.items():
        ids = encode(tokenizer, documents)
        np.save(DATA / f"{name}.npy", ids)
        (DATA / f"{name}.json").write_text(json.dumps(documents, ensure_ascii=False, indent=0), encoding="utf-8")
        stats[name] = {"documents": len(documents), "tokens": int(len(ids))}
    (DATA / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (DATA / "SOURCES.md").write_text(
        "# Sources du corpus\n\nArticles de Wikipédia en français, licence CC BY-SA 4.0.\n\n"
        + "".join(f"- https://fr.wikipedia.org/wiki/{urllib.parse.quote(t.replace(' ', '_'))}\n" for t in sources)
        + "\nLes exemples « Symptômes / Maladie » sont générés à partir de `diseases.py`.\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
