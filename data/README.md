# Données

Le dataset n'est pas versionné (plusieurs Go). Il faut le télécharger avant de lancer les notebooks.

1. Télécharger **CIC-DDoS2019** : <https://www.unb.ca/cic/datasets/ddos-2019.html>
2. Copier ces fichiers CSV dans `data/raw/` :
   - `DrDoS_DNS.csv`
   - `DrDoS_LDAP.csv`
   - `DrDoS_NetBIOS.csv`

Les notebooks de préparation créent ensuite les dossiers suivants :

| Dossier | Créé par | Contenu |
|---------|----------|---------|
| `processed/` | `notebooks/1_binary_standard/data_preparation.ipynb` | split 80/20 binaire, non rééquilibré |
| `processed_eq/` | `notebooks/2_binary_balanced/data_prep_reequilibrage.ipynb` | train rééquilibré (SMOTE + sous-échantillonnage) |
| `processed_class_weights/` | `notebooks/3_binary_weighted/data_preparation.ipynb` | split binaire pour les modèles `class_weight="balanced"` |
| `processed_multi/` | `notebooks/4_multiclass/data_prep_multiclass.ipynb` | attaques uniquement, label = type d'attaque |
