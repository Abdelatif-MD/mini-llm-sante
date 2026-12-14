"""Étape 6 : interface Streamlit."""
import streamlit as st

from diseases import DISEASES, URGENT
from generate import complete_word, generate, load, rank_diseases, symptom_prompt

st.set_page_config(page_title="Mini-LLM santé", page_icon="🩺")


@st.cache_resource
def get_model():
    return load()


model, tokenizer = get_model()
history = st.session_state.setdefault("history", [])
KNOWN = sorted({s for _, symptoms in DISEASES.values() for s in symptoms})

st.title("🩺 Mini-LLM : symptômes → maladie possible")
st.warning(
    "Projet pédagogique (TP). Ce petit modèle se trompe souvent et ne remplace pas un médecin. "
    "En cas de douleur dans la poitrine, de paralysie, de gêne pour respirer ou de fièvre avec "
    "nuque raide, appelez les secours."
)

with st.sidebar:
    mode = st.radio("Mode", ["Symptômes → maladie", "Compléter un mot", "Texte libre"])
    temperature = st.slider("Température (texte libre)", 0.0, 1.5, 0.7, 0.1)
    length = st.slider("Longueur (tokens, texte libre)", 10, 100, 50, 10)
    if st.button("Effacer l'historique"):
        history.clear()
    with st.expander("Symptômes connus du modèle"):
        st.write(", ".join(KNOWN))

for item in history:
    with st.chat_message("user"):
        st.write(item["prompt"])
    with st.chat_message("assistant"):
        st.markdown(item["answer"])

placeholder = {
    "Symptômes → maladie": "Ex. : fièvre élevée, toux sèche, courbatures",
    "Compléter un mot": "Ex. : diab (puis Entrée)",
    "Texte libre": "Ex. : Le diabète est",
}[mode]
prompt = st.chat_input(placeholder, max_chars=300)

if prompt:
    if mode == "Symptômes → maladie":
        ranked = rank_diseases(model, tokenizer, prompt)[:3]
        text = symptom_prompt(prompt).lower()
        lines = [f"**Maladies possibles** (score relatif du modèle, parmi {len(DISEASES)}) :", ""]
        lines += [f"{i}. **{name}** : {p:.0%}" for i, (name, p) in enumerate(ranked, 1)]
        if not any(symptom in text for symptom in KNOWN):
            lines += ["", "⚠️ Aucun symptôme reconnu tel quel : la réponse est très peu fiable."]
        if any(name in URGENT for name, _ in ranked):
            lines += ["", "🚨 Une des pistes peut être une urgence : consultez sans attendre."]
        lines += ["", "Ce n'est pas un diagnostic. Consultez un médecin."]
        answer = "\n".join(lines)
    elif mode == "Compléter un mot":
        # Symptômes connus dont un mot commence par ce qui est tapé, puis propositions du modèle.
        start = prompt.strip().lower()
        known = [s for s in KNOWN if s.startswith(start) or f" {start}" in s][:5]
        parts = []
        if known:
            parts.append("Symptômes connus : " + ", ".join(known))
        suggestions = complete_word(model, tokenizer, prompt)
        if suggestions:
            block = "\n".join(suggestions).replace("```", "'''")
            parts.append("Propositions du modèle :\n\n```text\n" + block + "\n```")
        answer = "\n\n".join(parts) or "Aucune proposition."
    else:
        continuation = generate(model, tokenizer, prompt, length, temperature)
        # Bloc de code : le texte généré est affiché tel quel, sans interprétation Markdown.
        answer = "```text\n" + (prompt + continuation).replace("```", "'''") + "\n```"
    history.append({"prompt": prompt, "answer": answer})
    st.rerun()
