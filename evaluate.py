"""Évaluation : perplexité, précision symptômes -> maladie, exemples de génération."""
import json
import math
import re

import numpy as np
import torch

from generate import ROOT, generate, load, rank_diseases, symptom_prompt

# Prompts écrits à la main, avec des formulations pas toujours identiques au corpus.
TESTS = [
    ("fièvre élevée, toux sèche, courbatures", "grippe"),
    ("soif excessive, envie fréquente d'uriner, vision floue", "diabète"),
    ("brûlure en urinant, urines troubles", "infection urinaire"),
    ("douleur d'un côté de la tête, gêne à la lumière, nausées", "migraine"),
    ("douleur forte dans la poitrine, sueurs froides, douleur dans le bras gauche", "infarctus du myocarde"),
    ("j'ai de la diarrhée et je vomis", "gastro-entérite"),
    ("mal à la tête et je tousse beaucoup", None),
    ("mon genou me fait mal quand je marche", "arthrose"),
]
FREE_PROMPTS = ["Le diabète est", "La grippe se transmet", "Les symptômes de l'asthme"]


@torch.no_grad()
def perplexity(model, data):
    size = model.cfg.block_size
    losses = []
    for i in range(0, len(data) - size - 1, size):
        chunk = torch.from_numpy(data[i:i + size + 1].astype(np.int64))[None]
        losses.append(model(chunk[:, :-1], chunk[:, 1:])[1].item())
    loss = sum(losses) / len(losses)
    return loss, math.exp(loss)


def main():
    torch.manual_seed(0)
    model, tokenizer = load()
    results = {}
    for name in ("text_val", "qa_val"):
        loss, ppl = perplexity(model, np.load(ROOT / "data" / f"{name}.npy"))
        results[name] = {"loss": round(loss, 3), "perplexite": round(ppl, 1)}

    documents = json.loads((ROOT / "data" / "qa_val.json").read_text(encoding="utf-8"))
    top1 = top3 = 0
    for document in documents:
        match = re.fullmatch(r"Symptômes : (.*)\.\nMaladie : (.*)\.", document)
        ranked = [name for name, _ in rank_diseases(model, tokenizer, match[1])[:3]]
        top1 += ranked[0] == match[2]
        top3 += match[2] in ranked
    results["combinaisons_inedites"] = {
        "n": len(documents),
        "top1": round(top1 / len(documents), 3),
        "top3": round(top3 / len(documents), 3),
    }

    results["prompts_manuels"] = [
        {"prompt": prompt, "attendu": expected,
         "top3": [(n, round(p, 2)) for n, p in rank_diseases(model, tokenizer, prompt)[:3]],
         "genere": generate(model, tokenizer, symptom_prompt(prompt), 15, temperature=0).strip()}
        for prompt, expected in TESTS
    ]
    results["texte_libre"] = [
        {"prompt": p, "suite": generate(model, tokenizer, p, 50, temperature=0.7)} for p in FREE_PROMPTS
    ]
    text = json.dumps(results, ensure_ascii=False, indent=2)
    (ROOT / "out" / "evaluation.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
