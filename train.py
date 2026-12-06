"""Entraînement, réglage, validation croisée par groupe et évaluation des 6 algorithmes de matching."""
import json
import random
import time
from collections import defaultdict

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import config
import db
import vision
from matching import FEATURES, WINDOW, Featurizer, _d
from text_utils import canonical_text, nlp_backend_name


def build_dataset(include_feedback=True, seed=42):
    """Paires (perdu, trouvé) : positives = même objet ; négatives difficiles + aléatoires."""
    rng = random.Random(seed)
    reports = db.fetch_reports()
    corpus = [canonical_text(r["description"]) for r in reports]
    tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(corpus)
    word_tfidf = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1).fit(corpus)
    feat = Featurizer(tfidf, word_tfidf)
    P = feat.prep_many(reports)
    vision.flush()
    byid = {r["report_id"]: r for r in P}
    lost = [r for r in P if r["kind"] == "lost"]
    found = [r for r in P if r["kind"] == "found"]
    pos_of = {r["object_uid"]: r for r in found if r["object_uid"]}
    by_cat = defaultdict(list)
    for r in found:
        by_cat[r["category"]].append(r)
    gid = {}
    G = lambda k: gid.setdefault(k, len(gid))
    X, y, g, rank_sets = [], [], [], []
    for L in lost:
        uid = L["object_uid"]
        if not uid:
            continue
        pool = [F for F in by_cat[L["category"]] if abs((_d(F["date"]) - _d(L["date"])).days) <= WINDOW]
        feats = {F["report_id"]: feat.pair(L, F) for F in pool}
        pos = pos_of.get(uid)
        if pos:
            X.append(feats[pos["report_id"]]); y.append(1); g.append(G(uid))
            ids = list(feats)
            rank_sets.append((G(uid), np.array([feats[i] for i in ids]), ids.index(pos["report_id"])))
        # Négatifs difficiles : même catégorie (et prioriser même couleur pour réduire les faux positifs)
        negs = [F for F in pool if F["object_uid"] != uid]
        same_color_negs = [F for F in negs if F.get("color") == L.get("color")]
        other_negs = [F for F in negs if F.get("color") != L.get("color")]
        hard = rng.sample(same_color_negs, min(2, len(same_color_negs))) + rng.sample(other_negs, min(2, len(other_negs)))
        for F in hard:
            X.append(feats[F["report_id"]]); y.append(0); g.append(G(uid))
        F = rng.choice(found)
        if F["object_uid"] != uid:
            X.append(feat.pair(L, F)); y.append(0); g.append(G(uid))
    n_fb = 0
    if include_feedback:
        for fb in db.feedback_rows():
            L, F = byid.get(fb["lost_id"]), byid.get(fb["found_id"])
            if L and F:
                X.append(feat.pair(L, F)); y.append(1 if fb["status"] == "confirmed" else 0)
                g.append(G(f"fb{fb['match_id']}")); n_fb += 1
    return (np.array(X, dtype=np.float32), np.array(y), np.array(g), rank_sets,
            tfidf, word_tfidf, {"reports": len(reports), "feedback_used": n_fb})


def zoo():
    imp = lambda: SimpleImputer(strategy="median")
    sc = lambda: StandardScaler()
    return {
        "Régression logistique": (
            make_pipeline(imp(), sc(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=0)),
            {"logisticregression__C": [0.1, 1.0, 5.0, 10.0]},
        ),
        "KNN": (
            make_pipeline(imp(), sc(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [5, 11, 17, 25], "kneighborsclassifier__weights": ["uniform", "distance"]},
        ),
        "SVM (RBF)": (
            make_pipeline(imp(), sc(), CalibratedClassifierCV(SVC(class_weight="balanced", random_state=0), cv=3, ensemble=False)),
            {"calibratedclassifiercv__estimator__C": [0.5, 1.0, 5.0], "calibratedclassifiercv__estimator__gamma": ["scale", "auto"]},
        ),
        "MLP": (
            make_pipeline(imp(), sc(), MLPClassifier((64, 32), max_iter=800, early_stopping=True, random_state=0)),
            {"mlpclassifier__alpha": [1e-4, 1e-3, 1e-2]},
        ),
        "Random Forest": (
            make_pipeline(imp(), RandomForestClassifier(class_weight="balanced_subsample", random_state=0, n_jobs=-1)),
            {"randomforestclassifier__n_estimators": [200, 350], "randomforestclassifier__max_depth": [6, 10, None], "randomforestclassifier__min_samples_leaf": [1, 3]},
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", random_state=0),
            {"learning_rate": [0.03, 0.08], "max_leaf_nodes": [15, 31], "min_samples_leaf": [10, 20]},
        ),
    }


def run(include_feedback=True, verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    X, y, g, rank_sets, tfidf, word_tfidf, info = build_dataset(include_feedback)
    log(f"{len(y)} paires ({int(y.sum())} positives), {len(rank_sets)} requêtes, vision={vision.backend_name()}, nlp={nlp_backend_name()}")
    results, ests, oofs, rocs = [], {}, {}, {}
    for name, (est, grid) in zoo().items():
        params = None
        if grid:
            gs = GridSearchCV(est, grid, scoring="average_precision", cv=GroupKFold(3), n_jobs=-1).fit(X, y, groups=g)
            est, params = gs.best_estimator_, {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
        oof, ranks = np.zeros(len(y)), []
        for tr, te in GroupKFold(5).split(X, y, g):
            m = clone(est).fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
            held = set(g[te])
            for grp, Xc, ti in rank_sets:
                if grp in held:
                    s = m.predict_proba(Xc)[:, 1]
                    ranks.append(int((s >= s[ti]).sum()))
        ranks = np.array(ranks)
        pred = oof >= 0.5
        results.append({
            "name": name, "params": params,
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, oof),
            "pr_auc": average_precision_score(y, oof),
            "top1": float((ranks == 1).mean()),
            "top3": float((ranks <= 3).mean()),
            "mrr": float((1 / ranks).mean()),
        })
        results[-1].update({k: round(v, 4) for k, v in results[-1].items() if isinstance(v, float)})
        fpr, tpr, _ = roc_curve(y, oof)
        grid_x = np.linspace(0, 1, 40)
        rocs[name] = {"fpr": grid_x.round(4).tolist(), "tpr": np.interp(grid_x, fpr, tpr).round(4).tolist()}
        ests[name], oofs[name] = est, oof
        log(f"  {name:24s} P={results[-1]['precision']:.3f} R={results[-1]['recall']:.3f} F1={results[-1]['f1']:.3f} PR-AUC={results[-1]['pr_auc']:.3f} ROC-AUC={results[-1]['roc_auc']:.3f} MRR={results[-1]['mrr']:.3f}")
    best = max(results, key=lambda r: (r["mrr"], r["pr_auc"]))
    final = clone(ests[best["name"]]).fit(X, y)
    joblib.dump({
        "model": final, "tfidf": tfidf, "word_tfidf": word_tfidf,
        "name": best["name"], "backend": vision.backend_name(),
        "nlp_backend": nlp_backend_name(), "features": FEATURES,
    }, config.MODEL_PATH)
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(X, y, g))
    m = clone(ests[best["name"]]).fit(X[tr], y[tr])
    pi = permutation_importance(m, X[te], y[te], scoring="average_precision", n_repeats=5, random_state=0, n_jobs=-1)
    tn, fp, fn, tp = confusion_matrix(y, oofs[best["name"]] >= 0.5).ravel()
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "backend": vision.backend_name(),
        "nlp_backend": nlp_backend_name(),
        "dataset": {**info, "pairs": int(len(y)), "positives": int(y.sum()), "rank_queries": len(rank_sets)},
        "models": results,
        "best": {
            "name": best["name"], "params": best["params"],
            "confusion": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "importance": dict(zip(FEATURES, pi.importances_mean.round(4).tolist())),
        },
        "roc": rocs,
    }
    config.REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"Meilleur modèle : {best['name']} ({time.time() - t0:.0f}s)")
    return report


if __name__ == "__main__":
    run()
