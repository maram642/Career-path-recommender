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
- `docs/` : documentation des phases et [architecture implémentée](./docs/ARCHITECTURE.md).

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

L'application nécessite les tables de graphe intégrées et le checkpoint GNN
sélectionné avec sa configuration. Ces fichiers ne sont pas inclus dans ce
dépôt : placez les données dans `data/` et les modèles dans `models/`, ou
reconstruisez-les avec les notebooks ci-dessous.

## Ordre du pipeline expérimental

Depuis la racine du projet, exécutez les notebooks avec un noyau Python où les
dépendances sont installées :

1. `notebooks/01_esco_exploration.ipynb` et `02_esco_preprocessing.ipynb`
   pour vérifier et préparer les fichiers ESCO disponibles.
2. `03_build_esco_graph_tables.ipynb`, puis `04_map_linkedin_to_esco.ipynb` et
   `05_build_integrated_graph.ipynb` pour construire les tables de graphe.
   La réexécution du mapping LinkedIn nécessite les fichiers sources LinkedIn,
   qui ne sont pas inclus dans le dépôt; les tables déjà préparées doivent être
   disponibles pour continuer sans ces sources.
3. `06_classical_ml_baselines.ipynb`, `07_graphsage.ipynb` et `08_rgcn.ipynb`
   pour entraîner et évaluer les modèles.
4. `09_phase7_evaluation.ipynb` pour comparer les résultats, sélectionner entre
   GraphSAGE et R-GCN sur la validation, puis écrire les résultats de test et le
   checkpoint/configuration sélectionnés.
5. Lancez l'application Streamlit.

La sélection GNN repose sur NDCG@10 de validation. Les métriques de classement
rapportées utilisent des candidats négatifs échantillonnés et ne représentent
pas un classement exhaustif de toutes les compétences ESCO. Les scores de
recommandation sont des scores de compatibilité non calibrés.

## Validation

```powershell
python -m pytest
```

Les données, modèles entraînés et rapports générés sont exclus du dépôt par
`.gitignore`. Les notebooks sont publiés sans leurs sorties enregistrées.
