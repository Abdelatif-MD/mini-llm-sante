"""Étape 5 : génération de texte et classement des maladies par le modèle."""
import functools
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from diseases import DISEASES
from model import GPT, GPTConfig

ROOT = Path(__file__).parent


def load(checkpoint=ROOT / "out" / "model.pt"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = GPT(GPTConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval()
    return model, Tokenizer.from_file(str(ROOT / "data" / "tokenizer.json"))


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens=80, temperature=0.8, top_k=40):
    ids = tokenizer.encode(prompt).ids
    end = tokenizer.token_to_id("<eos>")
    new = []
    for _ in range(max_new_tokens):
        context = torch.tensor([(ids + new)[-model.cfg.block_size:]])
        logits = model(context)[0][0, -1]
        if temperature <= 0:
            token = int(logits.argmax())
        else:
            logits = logits / temperature
            values, indices = torch.topk(logits, min(top_k, logits.numel()))
            token = int(indices[torch.multinomial(F.softmax(values, dim=-1), 1)])
        if token == end:
            break
        new.append(token)
    return tokenizer.decode(new)


WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")


@functools.cache
def vocabulary():
    """Mots réels du corpus d'entraînement et leur fréquence."""
    counts = Counter()
    for name in ("text_train", "qa_train"):
        for document in json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8")):
            counts.update(word.lower() for word in WORD.findall(document))
    return counts


@torch.no_grad()
def word_score(model, tokenizer, context, word):
    """Log-probabilité que le modèle donne au mot après le contexte."""
    before = [tokenizer.token_to_id("<eos>")] + tokenizer.encode(context).ids
    after = tokenizer.encode((" " if context else "") + word).ids
    ids = torch.tensor([(before + after)[-model.cfg.block_size:]])
    log_probs = F.log_softmax(model(ids[:, :-1])[0][0], dim=-1)
    first = ids.size(1) - len(after)
    return sum(log_probs[i - 1, ids[0, i]].item() for i in range(first, ids.size(1)))


def complete_word(model, tokenizer, text, n=5):
    """Termine le mot commencé ; si aucun mot plus long n'existe, propose le mot suivant.

    Les candidats sont des mots du corpus, classés par le modèle et par leur fréquence.
    """
    text = text.strip()
    if not text:
        return []
    words = vocabulary()
    last = re.search(r"[^\s']*$", text)[0]
    fragment = last.lower()
    longer = [w for w in words if fragment and w.startswith(fragment) and w != fragment and words[w] > 1]
    if longer:
        context, base = text[:len(text) - len(last)].rstrip(), text
        candidates = sorted(longer, key=lambda w: -words[w])[:40]
        endings = {w: w[len(fragment):] for w in candidates}
    else:
        context, base = text, text + " "
        candidates = [w for w, count in words.most_common(300) if count > 1]
        endings = {w: w for w in candidates}
    scores = {w: word_score(model, tokenizer, context, w) for w in candidates}
    if longer:
        scores = {w: score + math.log(words[w]) for w, score in scores.items()}
    best = sorted(candidates, key=lambda w: -scores[w])[:n]
    return [base + endings[w] for w in best]


def symptom_prompt(symptoms):
    text = unicodedata.normalize("NFC", symptoms).replace("’", "'").strip().rstrip(".").lower()
    return f"Symptômes : {text}.\nMaladie :"


@torch.no_grad()
def rank_diseases(model, tokenizer, symptoms):
    """Probabilité que le modèle donne à chaque maladie connue après le prompt.

    Les scores sont relatifs à la liste des maladies : ce n'est pas une probabilité médicale.
    """
    prompt_ids = tokenizer.encode(symptom_prompt(symptoms)).ids
    room = model.cfg.block_size - 16
    prompt_ids = prompt_ids[-room:]
    scores = []
    for disease in DISEASES:
        answer = tokenizer.encode(f" {disease}.").ids
        ids = torch.tensor([prompt_ids + answer])
        log_probs = F.log_softmax(model(ids[:, :-1])[0][0], dim=-1)
        positions = range(len(prompt_ids) - 1, ids.size(1) - 1)
        scores.append(sum(log_probs[p, ids[0, p + 1]].item() for p in positions))
    probs = F.softmax(torch.tensor(scores), dim=0).tolist()
    return sorted(zip(DISEASES, probs), key=lambda item: -item[1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    model, tokenizer = load()
    text = " ".join(sys.argv[1:]) or "fièvre élevée, toux sèche, courbatures"
    print(generate(model, tokenizer, symptom_prompt(text), max_new_tokens=15, temperature=0))
    for name, p in rank_diseases(model, tokenizer, text)[:3]:
        print(f"  {name}: {p:.0%}")
