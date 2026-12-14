# Rapport TP 10 : mini-LLM « symptômes → maladie possible »

Master ISI 2026/2027, Technologie émergente en système d'information.

## 1. Domaine et corpus

Domaine : santé. L'utilisateur saisit des symptômes, le modèle propose une maladie. C'est un exercice pédagogique, pas un outil de diagnostic.

- 35 articles de Wikipédia en français (CC BY-SA 4.0), voir `data/SOURCES.md`.
- Des exemples `Symptômes : … / Maladie : …` générés à partir d'une liste rédigée pour ce TP (`diseases.py`), non validée par un médecin.

## 2. Prétraitement et tokenisation

Normalisation Unicode et des espaces, suppression des titres, des sections annexes, des lignes courtes, des formules et des paragraphes en double. Tokenizer BPE de 4 000 tokens, entraîné sur les seules données d'entraînement.

| Ensemble | Documents | Tokens |
|---|---|---|
| Texte, entraînement | 2 534 | 208 682 |
| Texte, validation | 281 | 26 116 |
| Exemples, entraînement | 12 228 | 295 342 |
| Exemples, validation | 130 | 2 550 |

Les exemples de validation portent sur des ensembles de symptômes absents de l'entraînement, quel que soit leur ordre.

## 3. Architecture

GPT decoder-only : 4 couches, 4 têtes, embeddings de dimension 128, contexte de 128 tokens, embeddings positionnels appris, self-attention causale, poids partagés entre l'entrée et la sortie. Au total 1 321 728 paramètres, initialisés aléatoirement.

## 4. Entraînement

Cross-Entropy, AdamW, 4 000 itérations, batch de 32 (moitié texte, moitié exemples), environ 37 minutes sur CPU (Ryzen 5 5500U). Paramètres sauvegardés dans `out/model.pt`.

![Courbes de perte](out/loss.png)

| Itération | Texte (train / val) | Exemples (train / val) |
|---|---|---|
| 0 | 8,32 / 8,32 | 8,31 / 8,30 |
| 1 000 | 4,15 / 4,59 | 0,53 / 0,61 |
| 2 000 | 3,59 / 4,32 | 0,48 / 0,57 |
| 4 000 | 3,09 / 4,16 | 0,46 / 0,55 |

## 5. Évaluation et analyse

| Mesure | Résultat |
|---|---|
| Perplexité, texte de validation | 65,4 |
| Perplexité, exemples de validation | 1,7 |
| Maladie correcte sur 130 combinaisons inédites (top 1) | 100 % |

**Le score de 100 % ne mesure pas une compétence médicale.** Les combinaisons sont nouvelles, mais les symptômes et les formulations viennent des mêmes listes que l'entraînement, et ces listes distinguent bien les maladies.

Prompts écrits à la main :

| Prompt | Réponse | Appréciation |
|---|---|---|
| fièvre élevée, toux sèche, courbatures | grippe | correct |
| soif excessive, envie fréquente d'uriner, vision floue | diabète | correct |
| brûlure en urinant, urines troubles | infection urinaire | correct |
| douleur d'un côté de la tête, gêne à la lumière, nausées | migraine | correct |
| douleur forte dans la poitrine, sueurs froides, bras gauche | infarctus du myocarde | correct |
| j'ai de la diarrhée et je vomis | gastro-entérite (79 %) | correct |
| mal à la tête et je tousse beaucoup | rougeole (25 %) | peu fiable |
| mon genou me fait mal quand je marche | rougeole (14 %), attendu : arthrose | faux |

Le modèle reconnaît les formulations proches du corpus et échoue sur le langage courant. Les scores affichés sont relatifs aux 35 maladies : le modèle en propose toujours une, même pour une phrase sans rapport.

**Texte libre.** La grammaire est parfois plausible, mais le contenu est souvent faux. Exemple observé : « Le diabète est la rougeole est la cause de l'infarctus du myocarde. » Environ 200 000 tokens de texte sont trop peu pour apprendre des faits.

## 6. Interface

Streamlit (`app.py`), avec historique et trois modes :

- **Symptômes → maladie** : trois maladies les mieux classées par le modèle, avec avertissement.
- **Compléter un mot** : termine le mot commencé (ou propose le mot suivant) après la touche Entrée. Les candidats sont des mots du corpus, classés par le modèle et par leur fréquence. Sans ce filtre, le modèle inventait des mots.
- **Texte libre** : génération à partir d'un prompt, avec température et longueur réglables.

## 7. Limites et améliorations possibles

- Ajouter des formulations courantes et des synonymes dans les exemples.
- Permettre la réponse « je ne sais pas ».
- Élargir le corpus et faire valider la liste des symptômes par un professionnel de santé.
