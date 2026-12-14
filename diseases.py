"""Base de connaissances pédagogique : maladies courantes et symptômes typiques.

Liste simplifiée, rédigée pour ce TP. Elle n'a pas été validée par un médecin
et ne doit pas servir à un diagnostic.
Format : nom -> (titre Wikipédia, [symptômes]).
"""

DISEASES = {
    "grippe": ("Grippe", ["fièvre élevée", "toux sèche", "courbatures", "fatigue intense", "maux de tête", "frissons", "mal de gorge"]),
    "rhume": ("Rhume", ["nez qui coule", "nez bouché", "éternuements", "mal de gorge", "toux légère", "petite fièvre"]),
    "angine": ("Angine", ["mal de gorge intense", "douleur en avalant", "fièvre", "amygdales rouges", "ganglions du cou gonflés", "points blancs sur les amygdales"]),
    "bronchite": ("Bronchite", ["toux grasse", "crachats", "gêne dans la poitrine", "petite fièvre", "fatigue", "respiration sifflante"]),
    "pneumonie": ("Pneumonie", ["fièvre élevée", "toux avec crachats", "douleur dans la poitrine", "essoufflement", "frissons", "respiration rapide"]),
    "asthme": ("Asthme", ["respiration sifflante", "essoufflement", "oppression dans la poitrine", "toux la nuit", "crises après un effort"]),
    "sinusite": ("Sinusite", ["douleur au visage", "nez bouché", "écoulement nasal épais", "maux de tête en se penchant", "perte de l'odorat"]),
    "otite": ("Otite", ["douleur à l'oreille", "baisse de l'audition", "écoulement de l'oreille", "fièvre", "oreille bouchée"]),
    "conjonctivite": ("Conjonctivite", ["yeux rouges", "yeux qui grattent", "yeux collés au réveil", "larmoiement", "sensation de sable dans les yeux"]),
    "allergie saisonnière": ("Rhinite allergique", ["éternuements répétés", "nez qui coule", "yeux qui grattent", "nez qui gratte", "larmoiement", "symptômes au printemps"]),
    "gastro-entérite": ("Gastro-entérite", ["diarrhée", "vomissements", "nausées", "douleurs au ventre", "petite fièvre", "crampes abdominales"]),
    "intoxication alimentaire": ("Intoxication alimentaire", ["vomissements soudains", "diarrhée", "nausées", "crampes abdominales", "symptômes après un repas suspect"]),
    "ulcère gastrique": ("Ulcère gastroduodénal", ["brûlure à l'estomac", "douleur au creux du ventre", "douleur à jeun", "nausées", "selles noires"]),
    "reflux gastro-œsophagien": ("Reflux gastro-œsophagien", ["brûlure derrière le sternum", "remontées acides", "goût amer dans la bouche", "gêne après les repas", "toux en position allongée"]),
    "appendicite": ("Appendicite", ["douleur en bas à droite du ventre", "nausées", "perte d'appétit", "fièvre", "douleur qui augmente en marchant"]),
    "constipation": ("Constipation", ["selles rares", "selles dures", "ballonnements", "douleurs au ventre", "effort pour aller aux toilettes"]),
    "diabète": ("Diabète", ["soif excessive", "envie fréquente d'uriner", "fatigue", "perte de poids", "vision floue", "plaies qui guérissent lentement"]),
    "hypertension artérielle": ("Hypertension artérielle", ["tension élevée", "maux de tête le matin", "vertiges", "bourdonnements d'oreilles", "saignements de nez"]),
    "anémie": ("Anémie", ["pâleur", "fatigue", "essoufflement à l'effort", "vertiges", "mains froides", "ongles cassants"]),
    "hypothyroïdie": ("Hypothyroïdie", ["prise de poids", "frilosité", "fatigue", "peau sèche", "constipation", "lenteur"]),
    "hyperthyroïdie": ("Hyperthyroïdie", ["perte de poids", "palpitations", "nervosité", "transpiration excessive", "tremblements", "intolérance à la chaleur"]),
    "migraine": ("Migraine", ["douleur d'un côté de la tête", "douleur qui bat", "gêne à la lumière", "gêne au bruit", "nausées", "troubles visuels avant la douleur"]),
    "méningite": ("Méningite", ["fièvre élevée", "raideur de la nuque", "maux de tête violents", "gêne à la lumière", "vomissements", "confusion"]),
    "dépression": ("Dépression (psychiatrie)", ["tristesse persistante", "perte d'intérêt", "troubles du sommeil", "fatigue", "perte d'appétit", "idées noires"]),
    "infection urinaire": ("Infection urinaire", ["brûlure en urinant", "envie fréquente d'uriner", "urines troubles", "douleur au bas du ventre", "urines malodorantes"]),
    "calculs rénaux": ("Lithiase urinaire", ["douleur violente dans le bas du dos", "sang dans les urines", "nausées", "douleur qui descend vers l'aine", "agitation"]),
    "varicelle": ("Varicelle", ["boutons qui grattent", "petites vésicules sur le corps", "fièvre", "fatigue", "croûtes"]),
    "rougeole": ("Rougeole", ["fièvre élevée", "plaques rouges sur la peau", "yeux rouges", "toux", "nez qui coule", "taches blanches dans la bouche"]),
    "eczéma": ("Eczéma", ["peau sèche", "démangeaisons", "plaques rouges sur la peau", "peau qui suinte", "poussées répétées"]),
    "arthrose": ("Arthrose", ["douleur aux articulations à l'effort", "raideur le matin", "craquements", "genoux douloureux", "mobilité réduite"]),
    "tuberculose": ("Tuberculose", ["toux depuis plusieurs semaines", "sang dans les crachats", "sueurs nocturnes", "perte de poids", "fièvre le soir", "fatigue"]),
    "hépatite": ("Hépatite", ["jaunisse", "urines foncées", "fatigue intense", "douleur sous les côtes à droite", "nausées", "perte d'appétit"]),
    "paludisme": ("Paludisme", ["fièvre par accès", "frissons", "sueurs abondantes", "maux de tête", "courbatures", "retour d'un pays tropical"]),
    "infarctus du myocarde": ("Infarctus du myocarde", ["douleur forte dans la poitrine", "douleur dans le bras gauche", "sueurs froides", "essoufflement", "sensation de mort imminente"]),
    "accident vasculaire cérébral": ("Accident vasculaire cérébral", ["visage paralysé d'un côté", "faiblesse d'un bras", "difficulté à parler", "perte de la vision soudaine", "perte d'équilibre"]),
}

# Maladies qui demandent une prise en charge immédiate.
URGENT = {"infarctus du myocarde", "accident vasculaire cérébral", "méningite", "appendicite", "pneumonie"}
