# -*- coding: utf-8 -*-
"""Studiu de caz: Ridge vs Lasso pentru reducerea supra-antrenarii (Kaggle: Student Alcohol Consumption, student-mat.csv).
Rulare: python experiment.py [cale_catre_student-mat.csv]
"""
import os, sys, json, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

# ---------- 1. Incarcarea si curatarea datelor ----------
# Set Kaggle: "Student Alcohol Consumption" (UCI), fisierul student-mat.csv; tinta = G3 (nota finala)
# in Colab/Jupyter sys.argv contine argumente ale kernelului (ex. "-f"), deci se ia doar un argument care se termina in .csv
cale = next((a for a in sys.argv[1:] if a.endswith(".csv")), "student-mat.csv")
if not os.path.exists(cale):                  # daca fisierul nu e langa script (ex. Colab), se citeste din repository-ul GitHub
    cale = "https://raw.githubusercontent.com/Tudorrr323/Regularizare-Ridge-Lasso/main/student-mat.csv"
    print("student-mat.csv nu a fost gasit local; se citeste din GitHub")
df = pd.read_csv(cale)
n_dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
n_zero = int((df["G3"] == 0).sum())
df = df.drop(columns=["G1", "G2"])           # notele intermediare sunt aproape identice cu tinta (scurgere de informatie)
y = df["G3"]
X = pd.get_dummies(df.drop(columns=["G3"]), drop_first=True).astype(float)   # codificare one-hot a atributelor categoriale
print("instante:", len(df), "atribute initiale:", df.shape[1] - 1, "dupa codificare:", X.shape[1], "duplicate:", n_dup,
      "lipsa:", int(df.isna().sum().sum()), "G3=0:", n_zero)
stats = {"n": len(df), "p0": df.shape[1] - 1, "p": X.shape[1], "dup": n_dup, "n_zero": n_zero,
         "y_min": float(y.min()), "y_max": float(y.max()), "y_mean": float(y.mean()), "y_std": float(y.std())}

# ---------- 2. Modele ----------
# acelasi model de baza (regresie liniara pe atribute standardizate) cu 3 variante de penalizare
def make(model):
    return Pipeline([("sc", StandardScaler()),          # media/abaterea se calculeaza doar pe antrenare
                     ("m", model)])
GRID_R = np.logspace(-1, 4, 51)
GRID_L = np.logspace(-2, 1, 41)
def tuned(kind, seed):
    cv = KFold(10, shuffle=True, random_state=seed)
    if kind == "OLS":
        return make(LinearRegression())
    if kind == "Ridge":
        return GridSearchCV(make(Ridge()), {"m__alpha": GRID_R}, cv=cv,
                            scoring="neg_mean_squared_error", n_jobs=1)
    return GridSearchCV(make(Lasso(max_iter=100000)), {"m__alpha": GRID_L}, cv=cv,
                        scoring="neg_mean_squared_error", n_jobs=1)

def metrics(model, Xa, ya):
    p = model.predict(Xa); mse = mean_squared_error(ya, p)
    return dict(MAE=mean_absolute_error(ya, p), MSE=mse, RMSE=float(np.sqrt(mse)), R2=r2_score(ya, p))

def coefs(fitted):
    est = fitted.best_estimator_ if hasattr(fitted, "best_estimator_") else fitted
    return est.named_steps["m"].coef_

# ---------- 3. O singura impartire (seed 42) ----------
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=SEED)
single, coef1, cvcurve = {}, {}, {}
for k in ("OLS", "Ridge", "Lasso"):
    t0 = time.time(); m = tuned(k, SEED).fit(Xtr, ytr); dt = time.time() - t0
    tr, te = metrics(m, Xtr, ytr), metrics(m, Xte, yte)
    alpha = float(m.best_params_["m__alpha"]) if k != "OLS" else None
    c = coefs(m); coef1[k] = c
    cvr = float(np.sqrt(-m.best_score_)) if k != "OLS" else None
    single[k] = dict(train=tr, test=te, alpha=alpha, cv_rmse=cvr, nonzero=int((np.abs(c) > 1e-10).sum()),
                     l1=float(np.abs(c).sum()), l2=float(np.sqrt((c ** 2).sum())), time=dt)
    if k != "OLS":
        cvcurve[k] = (m.param_grid["m__alpha"] if hasattr(m, "param_grid") else None,
                      np.sqrt(-m.cv_results_["mean_test_score"]),
                      np.sqrt(-m.cv_results_["mean_test_score"]) * 0 + m.cv_results_["std_test_score"])
    print(k, json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in single[k].items() if a not in ("train", "test")}))
    print("  train", {a: round(b, 3) for a, b in tr.items()}); print("  test ", {a: round(b, 3) for a, b in te.items()})
stats["ntr"], stats["nte"] = len(Xtr), len(Xte)

# ---------- 4. 30 de impartiri aleatoare ----------
rep = {k: dict(tr_rmse=[], te_rmse=[], te_mae=[], te_r2=[], tr_r2=[], alpha=[], nz=[]) for k in ("OLS", "Ridge", "Lasso")}
for s in range(30):
    a, b, c_, d_ = train_test_split(X, y, test_size=0.25, random_state=1000 + s)
    for k in rep:
        m = tuned(k, s).fit(a, c_)
        tr, te = metrics(m, a, c_), metrics(m, b, d_)
        r = rep[k]; r["tr_rmse"].append(tr["RMSE"]); r["te_rmse"].append(te["RMSE"]); r["te_mae"].append(te["MAE"])
        r["te_r2"].append(te["R2"]); r["tr_r2"].append(tr["R2"])
        r["alpha"].append(float(m.best_params_["m__alpha"]) if k != "OLS" else np.nan)
        r["nz"].append(int((np.abs(coefs(m)) > 1e-10).sum()))
summ = {}
for k, r in rep.items():
    summ[k] = {q: (float(np.nanmean(v)), float(np.nanstd(v, ddof=1))) for q, v in r.items()}
    print(k, {q: (round(v[0], 3), round(v[1], 3)) for q, v in summ[k].items()})
def wil(a, b):
    a, b = np.array(rep[a]["te_rmse"]), np.array(rep[b]["te_rmse"])
    return dict(p=float(wilcoxon(a, b).pvalue), better=int((a < b).sum()), worse=int((a > b).sum()), equal=int((a == b).sum()))
tests = {"Ridge_vs_OLS": wil("Ridge", "OLS"), "Lasso_vs_OLS": wil("Lasso", "OLS"), "Lasso_vs_Ridge": wil("Lasso", "Ridge")}
print(tests)

# ---------- 5. Grafice ----------
from matplotlib.ticker import FuncFormatter
virg = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
col = {"OLS": "#7f7f7f", "Ridge": "#1f4e9c", "Lasso": "#c0392b"}
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6))
for i, k in enumerate(("Ridge", "Lasso")):
    g, rm, _ = cvcurve[k]
    ax[i].plot(g, rm, color=col[k], lw=2)
    ax[i].axvline(single[k]["alpha"], ls="--", color="k", lw=1)
    ax[i].set_xscale("log"); ax[i].yaxis.set_major_formatter(virg); ax[i].set_xlabel("α (scara logaritmică)"); ax[i].set_ylabel("RMSE validare încrucișată")
    ax[i].set_title(f"{k}: α ales = {single[k]['alpha']:.3g}".replace(".", ",")); ax[i].grid(alpha=.3)
fig.tight_layout(); fig.savefig("figura1_alpha.png", dpi=200, type="cairo") if False else fig.savefig("figura1_alpha.png", dpi=200)
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1, 1.2]})
bp = ax[0].boxplot([rep[k]["te_rmse"] for k in ("OLS", "Ridge", "Lasso")], tick_labels=["OLS", "Ridge", "Lasso"], patch_artist=True)
for p_, k in zip(bp["boxes"], ("OLS", "Ridge", "Lasso")): p_.set_facecolor(col[k]); p_.set_alpha(.6)
ax[0].yaxis.set_major_formatter(virg); ax[0].set_ylabel("RMSE pe setul de test"); ax[0].set_title("30 de împărțiri aleatoare"); ax[0].grid(alpha=.3)
xs = np.arange(3); w = 0.36
trm = [summ[k]["tr_rmse"][0] for k in ("OLS", "Ridge", "Lasso")]; trs = [summ[k]["tr_rmse"][1] for k in ("OLS", "Ridge", "Lasso")]
tem = [summ[k]["te_rmse"][0] for k in ("OLS", "Ridge", "Lasso")]; tes = [summ[k]["te_rmse"][1] for k in ("OLS", "Ridge", "Lasso")]
ax[1].bar(xs - w / 2, trm, w, yerr=trs, capsize=3, color="#9bb7d4", label="antrenare")
ax[1].bar(xs + w / 2, tem, w, yerr=tes, capsize=3, color="#e8a29a", label="test")
for x_, v in zip(xs - w / 2, trm): ax[1].text(x_, 0.1, f"{v:.2f}".replace(".", ","), ha="center", fontsize=9)
for x_, v in zip(xs + w / 2, tem): ax[1].text(x_, 0.1, f"{v:.2f}".replace(".", ","), ha="center", fontsize=9)
ax[1].yaxis.set_major_formatter(virg); ax[1].set_xticks(xs); ax[1].set_xticklabels(["OLS", "Ridge", "Lasso"]); ax[1].set_ylabel("RMSE mediu")
ax[1].set_title("Antrenare vs. test (medie ± abatere standard)"); ax[1].set_ylim(0, 5.6); ax[1].legend(loc="upper center", ncol=2); ax[1].grid(alpha=.3, axis="y")
fig.tight_layout(); fig.savefig("figura2_rezultate.png", dpi=200)

json.dump({"stats": stats, "single": single, "summ": summ, "tests": tests,
           "alphas_lasso": rep["Lasso"]["alpha"], "alphas_ridge": rep["Ridge"]["alpha"],
           "rep": {k: {q: [float(x) for x in v] for q, v in r.items()} for k, r in rep.items()}, "coef_l2_single": {k: float(single[k]["l2"]) for k in single}}, open("rezultate.json", "w"), indent=1)
