# Regularizare Ridge și Lasso — studiu de caz (Învățarea automată)

Studiu comparativ al metodelor **OLS**, **Ridge** și **Lasso** pentru reducerea supra-antrenării în regresie.

- **Set de date:** [Student Alcohol Consumption (Kaggle)](https://www.kaggle.com/datasets/uciml/student-alcohol-consumption), fișierul `student-mat.csv` (395 elevi, ținta `G3`; notele `G1` și `G2` sunt excluse).
- **Model de bază:** regresie liniară pe atribute standardizate; α ales prin validare încrucișată cu 10 partiții, doar pe setul de antrenare.
- **Evaluare:** MAE, MSE, RMSE, R² pe antrenare și test; 30 de împărțiri aleatoare; test Wilcoxon pe perechi.

## Rulare

```bash
pip install -r requirements.txt
python experiment.py student-mat.csv
```

Scriptul generează `rezultate.json`, `figura1_alpha.png` și `figura2_rezultate.png`. Seed-urile sunt fixate (`random_state = 42` pentru împărțirea principală, 1000–1029 pentru cele 30 de repetări), deci rezultatele sunt reproductibile. Rularea durează câteva minute.
