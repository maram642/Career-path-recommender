# Projet GNN

Recommandation de parcours professionnels avec des graphes de compétences et
des modèles de graph neural networks (GNN). Le projet combine des notebooks
d'exploration, de préparation des données, de construction de graphes,
d'entraînement et d'évaluation avec une application Streamlit.

## Contenu

- `app.py` : application de recommandation Streamlit.
- `notebooks/` : notebooks du pipeline, de l'exploration à la recommandation.
- `src/` : code de préparation, d'entraînement et de recommandation.
- `tests/` : tests automatisés.
- `docs/` : notes et documentation des phases du projet.

## Installation et lancement

Utilisez Python, créez un environnement virtuel, puis installez les dépendances :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Lancez l'application depuis la racine du projet :

```powershell
python -m streamlit run app.py
```

L'application nécessite les données de graphe intégrées et les poids du modèle
GraphSAGE attendus par le code. Ces fichiers ne sont pas inclus dans ce dépôt :
placez vos données et modèles localement dans `data/` et `models/` avant de
lancer l'application.

## Validation

```powershell
python -m pytest
```

Les données, modèles entraînés et rapports générés sont exclus du dépôt par
`.gitignore`. Les notebooks sont publiés sans leurs sorties enregistrées.
