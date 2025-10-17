
# Product Category Classifier (Title → Category)

Un proiect end‑to‑end pentru clasificarea automată a produselor pe categorii, pe baza **Product Title**.

## Ce conține

- `data/products.csv` – setul de date folosit la antrenare.
- `notebooks/` – notebook cu EDA, feature engineering, antrenare, evaluare.
- `scripts/train_model.py` – antrenează modelul și salvează artefactul `.pkl`.
- `scripts/predict_category.py` – încarcă modelul și prezice interactiv categoria pentru un titlu.
- `models/product_category_model.pkl` – modelul antrenat.
- `assets/confusion_matrix_top20.png` – matricea de confuzie (primele 20 de clase după suport).
- `requirements.txt`

## Instalare & rulare (local)

```bash
python -m venv .venv
source .venv/bin/activate   # (Windows: .venv\Scripts\activate)
pip install -r requirements.txt
```

### 1) Antrenare
```bash
python scripts/train_model.py --data data/products.csv --out models/product_category_model.pkl
```

### 2) Predicție interactivă
```bash
python scripts/predict_category.py --model models/product_category_model.pkl
# sau:
python scripts/predict_category.py --model models/product_category_model.pkl --title "iphone 7 32gb gold,4,3,Apple iPhone 7 32GB"
```

## Arhitectura soluției

- **Vectorizare text:** TF‑IDF pe cuvinte (1–2 n‑gram) + TF‑IDF pe caractere (3–5 n‑gram, `char_wb`) – robust la abrevieri, typo‑uri, coduri.
- **Feature engineering:** indicatori simpli extrași din titlu (nr. caractere, nr. tokeni, prezență cifre, lungimea maximă a unui token, raport majuscule).
- **Model:** `LinearSVC` (rapid, performant pe text scurt, multiclasă).
- **Pipeline scikit‑learn** end‑to‑end (`ColumnTransformer` + `Pipeline`) – același flux la antrenare și inferență.

## Evaluare

- Accuracy obținut pe *hold‑out* în rularea de referință: **0.9838**.
- Raport de clasificare complet în notebook.
- Matrice de confuzie (Top‑20 clase) în `assets/confusion_matrix_top20.png`.

> Notă: scorurile pot varia în funcție de splitul de date, versiuni de pachete etc.

## Test rapid (din cerință)

Titlu → Predicție (exemplu din acest model):
- iphone 7 32gb gold,4,3,Apple iPhone 7 32GB → `Mobile Phones`
- olympus e m10 mark iii geh use silber → `Digital Cameras`
- kenwood k20mss15 solo → `Microwaves`
- bosch wap28390gb 8kg 1400 spin → `Washing Machines`
- bosch serie 4 kgv39vl31g → `Fridge Freezers`
- smeg sbs8004po → `Dishwashers` *(modelul poate confunda ocazional cu `Fridge Freezers`)*

## Structură recomandată repo

```
ProductCategoryML/
├── assets/
│   └── confusion_matrix_top20.png
├── data/
│   └── products.csv
├── models/
│   └── product_category_model.pkl
├── notebooks/
│   └── 01_eda_training_evaluation.ipynb
├── scripts/
│   ├── predict_category.py
│   └── train_model.py
└── requirements.txt
```

## Idei de îmbunătățire

- Tuning hiperparametri (grid/random search) pentru `C`, n‑gram, `min_df`.
- Curățare suplimentară a titlurilor (normalizare branduri, mapări sinonime).
- Re‑echilibrare clase (class weights).
- Modele alternative: `LogisticRegression`, `ComplementNB`, ensemble stacking.
- Export în format ONNX/PMML sau API `FastAPI` pentru servire online.

---

**Autor:** Atodiresei Gheorghe Daniel  
**Ultima actualizare:** 2025-10-17
