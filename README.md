# TP 10 : mini-LLM « symptômes → maladie possible »

Petit GPT écrit en PyTorch et entraîné à partir de zéro. Projet pédagogique : il ne fait pas de diagnostic.

## Lancer l'interface (PowerShell, depuis ce dossier)

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

## Tout refaire

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe prepare_data.py
.venv\Scripts\python.exe train.py --iters 4000 --eval-every 250
.venv\Scripts\python.exe evaluate.py
```

## Fichiers

| Fichier | Rôle | Étape |
|---|---|---|
| `diseases.py` | 35 maladies et leurs symptômes | 1 |
| `prepare_data.py` | Wikipédia, nettoyage, découpage, tokenizer BPE | 1, 2 |
| `model.py` | GPT : embeddings, self-attention, blocs, sortie | 3 |
| `train.py` | Entraînement, courbe de perte, sauvegarde | 4 |
| `generate.py`, `evaluate.py` | Génération et évaluation | 5 |
| `app.py` | Interface Streamlit | 6 |

Les résultats et leur analyse sont dans `RAPPORT.md`. Les sources du corpus sont dans `data/SOURCES.md`.
