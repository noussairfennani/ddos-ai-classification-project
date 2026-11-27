# DDoS AI Classification

Détection et classification d'attaques **DDoS** par apprentissage automatique sur le dataset
**CIC-DDoS2019**, avec une application **Streamlit** pour analyser un fichier de flux réseau.

Le projet compare trois algorithmes (Decision Tree, Random Forest, Logistic Regression) selon trois
façons de traiter le fort déséquilibre des classes, puis ajoute un modèle « spécialiste » qui
identifie le type d'attaque.

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2+-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.20+-FF4B4B?logo=streamlit&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Sommaire

1. [Approches](#approches)
2. [Structure du dépôt](#structure-du-dépôt)
3. [Installation](#installation)
4. [Utilisation](#utilisation)
5. [Résultats](#résultats)
6. [Application Streamlit](#application-streamlit)
7. [Limites](#limites)
8. [Crédits](#crédits)

---

## Approches

| # | Approche | Traitement du déséquilibre | Dossier |
|---|----------|----------------------------|---------|
| 1 | Binaire standard | aucun | `notebooks/1_binary_standard/` |
| 2 | Binaire équilibrée | SMOTE + sous-échantillonnage aléatoire | `notebooks/2_binary_balanced/` |
| 3 | Binaire pondérée | `class_weight="balanced"` | `notebooks/3_binary_weighted/` |
| 4 | Multiclasse | modèle spécialiste sur les attaques seules | `notebooks/4_multiclass/` |

Le pipeline final fonctionne en deux étapes :

```
Flux réseau ──► Modèle binaire ──► Normal ? ──► oui : FLUX NORMAL
                                     │
                                     └─ non ──► Modèle spécialiste ──► DrDoS_DNS / DrDoS_LDAP / DrDoS_NetBIOS
```

### Préparation des données

1. Fusion de `DrDoS_DNS.csv`, `DrDoS_LDAP.csv` et `DrDoS_NetBIOS.csv` (11,35 M de flux).
2. Remplacement des valeurs infinies, suppression des lignes contenant des NaN.
3. Création du label binaire : `0 = BENIGN`, `1 = attaque`.
4. Suppression des identifiants (IP, ports, Flow ID, Timestamp…) : il reste **77 features**.
5. Split 80/20 stratifié (`random_state=42`).

Le déséquilibre est extrême : **6 633 flux bénins pour 11 013 411 attaques** (environ 0,06 %).

---

## Structure du dépôt

```
ddos-ai-classification-project/
├── app.py                       ← application Streamlit
├── requirements.txt
├── data/
│   ├── README.md                ← instructions de téléchargement du dataset
│   └── raw/                     ← CSV CIC-DDoS2019 (non versionnés)
├── models/
│   ├── feature_columns.json     ← les 77 features attendues par les modèles
│   ├── binary_standard/         ← .pkl générés par les notebooks (non versionnés)
│   ├── binary_balanced/
│   ├── binary_weighted/
│   └── multiclass/
└── notebooks/
    ├── 1_binary_standard/       ← data_preparation, decision_tree, logistic_regression, random_forest
    ├── 2_binary_balanced/       ← data_prep_reequilibrage, decision_tree, logistic_regression, random_forest
    ├── 3_binary_weighted/       ← data_preparation, *_class_weight
    └── 4_multiclass/            ← data_prep_multiclass, random_forest_multiclasses, pipeline_classification_finale
```

---

## Installation

```bash
git clone https://github.com/noussairfennani/ddos-ai-classification-project.git
cd ddos-ai-classification-project
pip install -r requirements.txt
```

Prévoir **16 Go de RAM ou plus** : les notebooks chargent plusieurs millions de lignes en mémoire.

Téléchargez ensuite le dataset en suivant [`data/README.md`](data/README.md).

---

## Utilisation

### 1. Préparer les données et entraîner les modèles

Lancer Jupyter depuis la racine du dépôt, puis exécuter pour chaque approche le notebook de
préparation **avant** les notebooks d'entraînement :

```bash
jupyter notebook
```

| Approche | 1. Préparation | 2. Entraînement |
|----------|----------------|-----------------|
| Standard | `1_binary_standard/data_preparation.ipynb` | `decision_tree`, `logistic_regression`, `random_forest` |
| Équilibrée | `2_binary_balanced/data_prep_reequilibrage.ipynb` | `decision_tree`, `logistic_regression`, `random_forest` |
| Pondérée | `3_binary_weighted/data_preparation.ipynb` | `*_class_weight` |
| Multiclasse | `4_multiclass/data_prep_multiclass.ipynb` | `random_forest_multiclasses`, puis `pipeline_classification_finale` |

Chaque notebook d'entraînement enregistre son modèle dans `models/<approche>/`.
`pipeline_classification_finale.ipynb` utilise le Random Forest de `models/binary_standard/` et le
spécialiste de `models/multiclass/` : il faut donc avoir entraîné les deux.

### 2. Lancer l'application

```bash
streamlit run app.py
```

---

## Résultats

Les chiffres ci-dessous proviennent des sorties enregistrées dans les notebooks.

### Détection binaire

Le jeu de test standard et pondéré contient **2 204 009 flux, dont 1 327 bénins**. Avec un tel
déséquilibre, l'accuracy n'a presque aucun sens : il faut regarder les scores de la classe *Normal*.

| Approche | Modèle | Accuracy | Normal : précision | Normal : rappel | Normal : F1 |
|----------|--------|---------:|-------------------:|----------------:|------------:|
| Standard | Decision Tree | 99,9990 % | 0,99 | 0,99 | 0,99 |
| Standard | Random Forest | 99,9989 % | 0,99 | 0,99 | 0,99 |
| Standard | Logistic Regression | 99,9837 % | 0,89 | 0,83 | 0,86 |
| Pondérée | Decision Tree | 99,9969 % | 0,96 | 0,99 | 0,97 |
| Pondérée | Random Forest | 99,9966 % | 0,96 | 0,99 | 0,97 |
| Pondérée | Logistic Regression | 99,97 % | 0,69 | 0,99 | 0,81 |
| Équilibrée* | Decision Tree | 99,8089 % | 1,00 | 1,00 | 1,00 |
| Équilibrée* | Random Forest | 99,9793 % | 1,00 | 1,00 | 1,00 |
| Équilibrée* | Logistic Regression | 99,7943 % | 1,00 | 1,00 | 1,00 |

\* Dans l'approche équilibrée, le **jeu de test est lui aussi rééquilibré** avec SMOTE
(220 268 / 220 268). Il contient donc des flux bénins synthétiques, et ces scores ne sont pas
directement comparables aux deux autres lignes.

À retenir :

- Les modèles à base d'arbres séparent presque parfaitement trafic normal et attaques.
- La pondération des classes augmente le rappel du trafic normal de la Régression Logistique
  (0,83 → 0,99), au prix de sa précision (0,89 → 0,69).

### Classification multiclasse (modèle spécialiste)

Random Forest (`class_weight="balanced"`) entraîné sur les attaques seules. Jeu de test : 2 202 683 flux.

| Classe | Précision | Rappel | F1 | Support |
|--------|----------:|-------:|---:|--------:|
| DrDoS_DNS | 0,90 | 0,58 | 0,71 | 981 733 |
| DrDoS_LDAP | 0,47 | 0,85 | 0,61 | 428 260 |
| DrDoS_NetBIOS | 1,00 | 1,00 | 1,00 | 792 690 |
| **Macro avg** | 0,79 | 0,81 | **0,77** | |

**Accuracy : 78,50 %.** NetBIOS est parfaitement reconnu. En revanche, DNS et LDAP sont souvent
confondus : ce sont deux attaques par réflexion UDP dont les flux se ressemblent beaucoup.

---

## Application Streamlit

`app.py` permet de :

- choisir le mode (binaire standard, équilibrée ou pondérée) et l'algorithme ;
- télécharger un template CSV contenant les 77 colonnes attendues ;
- importer un CSV de flux. Les colonnes sont alignées automatiquement : celles qui manquent sont
  mises à 0, et les valeurs infinies ou non numériques sont nettoyées ;
- afficher la répartition sain / attaque, la liste des menaces et l'exporter en CSV ;
- consulter un journal technique (modèle utilisé, scaler, prétraitement).

Le scaler n'est appliqué qu'à la Régression Logistique : c'est le seul modèle entraîné sur des
données normalisées. L'application a besoin des modèles `.pkl` produits par les notebooks.

---

## Limites

- **Peu de trafic bénin** (6 633 flux) : les excellents scores binaires reflètent surtout ce
  dataset et ne garantissent pas les mêmes performances sur un réseau réel.
- Seuls trois types d'attaques sont utilisés (DNS, LDAP, NetBIOS) parmi ceux de CIC-DDoS2019.
- Confusion DNS / LDAP dans le modèle multiclasse.
- Le mode multiclasse n'est pas encore intégré à l'application : il est démontré dans
  `notebooks/4_multiclass/pipeline_classification_finale.ipynb`.

---

## Crédits

- Projet original : [Saad-Sadki/ddos_ai_classification](https://github.com/Saad-Sadki/ddos_ai_classification)
- Dataset : [CIC-DDoS2019](https://www.unb.ca/cic/datasets/ddos-2019.html), Canadian Institute for Cybersecurity (UNB)

## Licence

Distribué sous licence MIT. Voir [`LICENSE`](LICENSE).
