"""Fase 9b — Afinado anidado de la LR CORREGIDO (revisión independiente, 2026-12-09).
`07_afinado_anidado.py` usó liblinear (penaliza el intercepto). Aquí se repite el afinado (mismos folds externos 0–4, interno 3 folds,
30 pruebas, semilla 42) con liblinear (reproduce el defecto) y con lbfgs/saga (correcto) y se compara con la LR de C=1 (fase8).
Salida: reports/afinado_lr_corregido_fase9b.txt (vía tee). Código adaptado del script del ml-engineer revisor; ejecutado y verificado aquí.
"""
import sys, warnings, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, optuna, preproc, validacion as V  # noqa: E402
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC, brier_score_loss as BR
S=42
def est(p, modo):
    if modo=="liblinear": return LogisticRegression(C=p["C"],penalty=p["penalty"],solver="liblinear",max_iter=2000)
    return LogisticRegression(C=p["C"],penalty=p["penalty"],solver=("lbfgs" if p["penalty"]=="l2" else "saga"),max_iter=20000,tol=1e-6)
def tarea(i,tr,te,sg,modo,X,y):
    warnings.simplefilter("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
    Xtr,ytr=X.iloc[tr],y[tr]; interno=list(StratifiedKFold(3,shuffle=True,random_state=S+i).split(Xtr,ytr))
    def obj(t):
        p=dict(C=t.suggest_float("C",1e-4,1e2,log=True),penalty=t.suggest_categorical("penalty",["l2","l1"]))
        sc=[]
        for k,(a,b) in enumerate(interno):
            m=preproc.construir(est(p,modo),escalar=True,sin_gpa=sg).fit(Xtr.iloc[a],ytr[a])
            sc.append(AP(ytr[b],m.predict_proba(Xtr.iloc[b])[:,1])); t.report(float(np.mean(sc)),k)
            if t.should_prune(): raise optuna.TrialPruned()
        return float(np.mean(sc))
    st=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=S+i*7+(1 if sg else 0)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5,n_warmup_steps=0))
    st.optimize(obj,n_trials=30)
    m=preproc.construir(est(st.best_params,modo),escalar=True,sin_gpa=sg).fit(Xtr,ytr)
    p=m.predict_proba(X.iloc[te])[:,1]
    return dict(modo=modo,var="sin" if sg else "con",fold=i,**st.best_params,interno=st.best_value), te, p
d=V.cargar_dev(); y=d.dropout.to_numpy(); X=d.drop(columns=["id","dropout"])
folds=[(i,tr,te) for i,tr,te in V.folds(d) if i<5]
res=Parallel(n_jobs=8)(delayed(tarea)(i,tr,te,sg,mo,X,y) for mo in ("liblinear","correcto") for sg in (False,True) for i,tr,te in folds)
f8=np.load(V.RAIZ/"reports/oof/fase8_oof.npz")
oof={}
rows=[]
for r,te,p in res:
    oof.setdefault((r["modo"],r["var"]),np.full(len(y),np.nan))[te]=p
    c1=f8[f"LR|{r['var']}_gpa"][0][te]
    r.update(PR=AP(y[te],p),AUC=AUC(y[te],p),Brier=BR(y[te],p),pmed=p.mean(),
             PR_C1=AP(y[te],c1),AUC_C1=AUC(y[te],c1),Brier_C1=BR(y[te],c1)); rows.append(r)
R=pd.DataFrame(rows); pd.options.display.width=250
print(R.to_string(index=False,float_format=lambda v:f"{v:.4g}"))
for (mo,v),g in R.groupby(["modo","var"]):
    dPR=g.PR-g.PR_C1; dA=g.AUC-g.AUC_C1; dB=g.Brier-g.Brier_C1
    print(f"{mo:9} {v}: PR {g.PR.mean():.4f} vs C1 {g.PR_C1.mean():.4f} | ΔPR {dPR.mean():+.4f}±{dPR.std():.4f} (pos {int((dPR>0).sum())}/5)"
          f" | ΔAUC {dA.mean():+.4f}±{dA.std():.4f} | Brier {g.Brier.mean():.4f} vs {g.Brier_C1.mean():.4f} ΔBrier {dB.mean():+.4f}±{dB.std():.4f} (mejor {int((dB<0).sum())}/5)")
np.savez(V.RAIZ/"reports/oof/fase9b_lr_corregida_oof.npz",**{f"{a}|{b}":v for (a,b),v in oof.items()})
for k,o in oof.items(): print("agrupado",k,f"PR {AP(y,o):.4f} AUC {AUC(y,o):.4f} Brier {BR(y,o):.4f}")
