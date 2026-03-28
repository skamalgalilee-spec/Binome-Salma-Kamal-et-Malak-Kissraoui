# ⚡ RAPPORT D'ANALYSE — Classification des Secteurs Économiques par Dynamisme

> *Un voyage au cœur des données sectorielles : entre règles métier, apprentissage automatique et clustering non supervisé.*

---

## 🗂️ Table des Matières

1. [Présentation du jeu de données](#données)
2. [Étape 1 — Classification par règles métier](#règles)
3. [Étape 2 — Modèle supervisé : Random Forest](#random-forest)
4. [Étape 3 — Clustering non supervisé : K-Means](#kmeans)
5. [Synthèse comparative](#synthèse)
6. [Observations & limites](#limites)

---

## 📊 1. Présentation du jeu de données {#données}

Le notebook exploite un **jeu de données synthétique** couvrant **4 secteurs économiques** observés sur **2 années (2018–2019)**.

| Secteur | Année | PIB sectoriel | Croissance PIB | Emplois | Croissance Emploi | Crédit | Croissance Crédit | Dynamisme (label) |
|---------|-------|---------------|----------------|---------|-------------------|--------|-------------------|-------------------|
| Agriculture | 2018 | 120 000 | +5,2 % | 3 500 000 | +2,1 % | 20 000 | +4,5 % | croissance |
| Agriculture | 2019 | 115 000 | −4,1 % | 3 400 000 | −2,0 % | 19 000 | −3,0 % | déclin |
| Industrie | 2018 | 200 000 | +3,5 % | 1 200 000 | +1,5 % | 80 000 | +5,0 % | croissance |
| Industrie | 2019 | 202 000 | +1,0 % | 1 210 000 | +0,5 % | 82 000 | +2,0 % | stable |
| Services | 2018 | 300 000 | +4,2 % | 2 500 000 | +2,0 % | 150 000 | +6,5 % | croissance |
| BTP | 2019 | 90 000 | −2,5 % | 900 000 | −1,2 % | 40 000 | −1,0 % | déclin |

**Variables clés utilisées pour la modélisation :**
- `croissance_PIB` — variation du produit intérieur brut sectoriel
- `croissance_emploi` — variation de l'emploi sectoriel
- `croissance_credit` — variation du crédit alloué au secteur

---

## 📐 2. Étape 1 — Classification par règles métier {#règles}

### Logique appliquée

```python
def classifier(row):
    if row["croissance_PIB"] > 3 and row["croissance_emploi"] > 1:
        return "croissance"
    elif row["croissance_PIB"] < -1:
        return "declin"
    else:
        return "stable"
```

### Résultats

| Secteur / Année | Label original | Label calculé | ✅ Cohérence |
|-----------------|---------------|---------------|-------------|
| Agriculture 2018 | croissance | croissance | ✅ |
| Agriculture 2019 | déclin | déclin | ✅ |
| Industrie 2018 | croissance | croissance | ✅ |
| Industrie 2019 | stable | stable | ✅ |
| Services 2018 | croissance | croissance | ✅ |
| BTP 2019 | déclin | déclin | ✅ |

> **→ Concordance parfaite entre les labels initiaux et la classification par règles.** Le modèle à base de seuils est parfaitement aligné avec la logique métier.

---

## 🌲 3. Étape 2 — Modèle supervisé : Random Forest {#random-forest}

### Préparation des données

- Variable cible encodée numériquement : `déclin = 0`, `stable = 1`, `croissance = 2`
- Séparation entraînement/test : **70% / 30%** (soit 4 lignes / 2 lignes)
- Features : `croissance_PIB`, `croissance_emploi`, `croissance_credit`

### Hyperparamètres du modèle

```python
RandomForestClassifier(n_estimators=100, random_state=42)
```

### Rapport de classification

```
              precision    recall  f1-score   support

           0       1.00      1.00      1.00         1   ← déclin
           2       1.00      1.00      1.00         1   ← croissance

    accuracy                           1.00         2
   macro avg       1.00      1.00      1.00         2
weighted avg       1.00      1.00      1.00         2
```

### Importance des variables

| Rang | Variable | Importance relative |
|------|----------|----------------------|
| 🥇 1 | `croissance_PIB` | ████████████ Dominante |
| 🥈 2 | `croissance_emploi` | ██████ Secondaire |
| 🥉 3 | `croissance_credit` | ████ Tertiaire |

> **→ Accuracy de 100% sur l'ensemble de test.** À nuancer fortement : l'échantillon de test ne comporte que **2 observations**, ce qui rend cette métrique peu fiable statistiquement. Ce résultat illustre la méthodologie, non la robustesse du modèle.

---

## 🔵 4. Étape 3 — Clustering non supervisé : K-Means {#kmeans}

### Normalisation préalable

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Les données ont été standardisées (moyenne 0, variance 1) avant d'appliquer K-Means, ce qui est essentiel pour éviter les biais liés aux différentes échelles.

### Configuration K-Means

```python
KMeans(n_clusters=3, random_state=42)
```

### Attribution des clusters

| Secteur / Année | Dynamisme (règle) | Cluster assigné |
|-----------------|-------------------|-----------------|
| Agriculture 2018 | croissance | **0** |
| Agriculture 2019 | déclin | **2** |
| Industrie 2018 | croissance | **0** |
| Industrie 2019 | stable | **0** |
| Services 2018 | croissance | **0** |
| BTP 2019 | déclin | **1** |

### Tableau croisé : Dynamisme × Cluster

| | Cluster 0 | Cluster 1 | Cluster 2 |
|---|-----------|-----------|-----------|
| **croissance** | 3 | 0 | 0 |
| **déclin** | 0 | 1 | 1 |
| **stable** | 1 | 0 | 0 |

> **→ K-Means regroupe correctement les 3 secteurs en croissance dans le cluster 0.** Les secteurs en déclin sont scindés en deux clusters distincts (1 et 2), ce qui reflète leurs profils légèrement différents. Le secteur stable (Industrie 2019) partage le cluster 0, ce qui peut s'expliquer par la proximité de ses indicateurs avec ceux des secteurs en croissance modérée.

---

## 🔍 5. Synthèse comparative {#synthèse}

| Approche | Type | Précision | Points forts | Limites |
|----------|------|-----------|--------------|---------|
| **Règles métier** | Explicite, déterministe | ✅ 100% concordance | Interprétable, auditable | Rigide, dépend des seuils définis |
| **Random Forest** | Supervisé | ✅ 100% (sur 2 obs.) | Capture des non-linéarités | Échantillon trop petit pour être significatif |
| **K-Means** | Non supervisé | Cohérent | Aucun label requis | Clusters non nommés automatiquement |

---

## ⚠️ 6. Observations & Limites {#limites}

### Limites structurelles

1. **Très faible taille du dataset** — 6 observations ne permettent pas d'évaluer la robustesse d'un modèle ML. Les métriques affichées (accuracy = 100%) sont trompeuses.

2. **Surapprentissage probable** — Avec 100 arbres pour 4 points d'entraînement, le Random Forest mémorise parfaitement les données sans généraliser.

3. **Séparation train/test déséquilibrée** — 4 lignes d'entraînement, 2 lignes de test : les évaluations ne sont pas statistiquement fiables.

### Ce que le notebook démontre bien

- ✅ La **pipeline complète** d'un projet de classification : ingestion → règles → ML supervisé → clustering
- ✅ L'utilisation de **scikit-learn** (RandomForest, KMeans, StandardScaler, train_test_split)
- ✅ La **visualisation** des résultats (countplot, heatmap de confusion, barplot d'importance, scatter K-Means)
- ✅ La **comparaison** entre approche par règles et apprentissage automatique

### Recommandations pour aller plus loin

- Enrichir le dataset avec davantage de secteurs et d'années
- Tester la validation croisée (cross-validation) pour des évaluations plus robustes
- Explorer d'autres algorithmes : Gradient Boosting, SVM, ou réseaux de neurones
- Automatiser la détermination du nombre optimal de clusters (méthode du coude, silhouette score)

---

*— Rapport généré à partir du notebook `Classification_des_secteurs_économiques_par_dynamisme.ipynb`*
