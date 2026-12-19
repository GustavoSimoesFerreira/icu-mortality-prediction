"""Train and evaluate the 28-day mortality models.

  1. load the processed data and make the stratified train/test split;
  2. fit a logistic-regression baseline and the shared XGBoost pipeline
     (no class weights, so probabilities can be read as risks);
  3. evaluate on the test set: AUROC, AUPRC, Brier, calibration intercept and
     slope, plus bootstrap 95% CIs and the paired XGBoost - LogReg difference;
  4. audit fairness across subgroups;
  5. explain XGBoost with SHAP and plot calibration curves;
  6. save metrics, figures and the fitted pipeline.

Run it with configs/model_sensitivity.yaml for the sensitivity analysis.

Usage:
    python -m src.models.train --config configs/model.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import bootstrap_ci, compute_metrics, fairness_by_group
from src.explain.shap_summary import save_shap_summary
from src.features.preprocess import build_preprocessor, load_split
from src.models.pipeline import make_pipeline


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_calibration_plot(curves: dict, out_path: Path) -> None:
    """Plot calibration curves for the trained models."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    for name, (prob_true, prob_pred) in curves.items():
        plt.plot(prob_pred, prob_true, marker="o", label=name)
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed frequency")
    plt.title("Calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def print_table(title: str, df: pd.DataFrame) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the risk models.")
    parser.add_argument("--config", default="configs/model.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)

    # 1. Data
    x_tr, x_te, y_tr, y_te, _g_tr, g_te = load_split(cfg)
    print(f"Train rows: {len(x_tr):,} | Test rows: {len(x_te):,} "
          f"| Positive rate (train): {y_tr.mean():.1%}")

    threshold = cfg["evaluation"]["threshold"]
    results, calibration = {}, {}

    # 2a. Logistic-regression baseline: same preprocessing, no class weights.
    lr_pipe = Pipeline([
        ("pre", build_preprocessor(x_tr, cfg)),
        ("clf", LogisticRegression(max_iter=1000)),
    ]).fit(x_tr, y_tr)
    p_lr = lr_pipe.predict_proba(x_te)[:, 1]
    results["logistic_regression"] = compute_metrics(y_te, p_lr, threshold)
    calibration["Logistic Regression"] = calibration_curve(y_te, p_lr, n_bins=10)

    # 2b. XGBoost: the pipeline also used by the agent and the demo.
    xgb_pipe = make_pipeline(x_tr, cfg).fit(x_tr, y_tr)
    p_xgb = xgb_pipe.predict_proba(x_te)[:, 1]
    results["xgboost"] = compute_metrics(y_te, p_xgb, threshold)
    calibration["XGBoost"] = calibration_curve(y_te, p_xgb, n_bins=10)

    pre = xgb_pipe.named_steps["pre"]
    xgb = xgb_pipe.named_steps["clf"]
    xt_te = pre.transform(x_te)
    feature_names = pre.get_feature_names_out()

    # 3. Bootstrap 95% CIs; for XGBoost also the paired difference vs LogReg.
    metric_fns = {"auroc": roc_auc_score, "auprc": average_precision_score,
                  "brier": brier_score_loss}
    uncertainty = {
        "xgboost": {k: bootstrap_ci(y_te, p_xgb, p_lr, metric=f) for k, f in metric_fns.items()},
        "logistic_regression": {k: bootstrap_ci(y_te, p_lr, metric=f) for k, f in metric_fns.items()},
    }
    print("\nBootstrap 95% CIs (diff_* = XGBoost minus LogReg):")
    print(json.dumps(uncertainty, indent=2))

    metrics_df = pd.DataFrame(results).T.reset_index(names="model")
    print_table("MODEL COMPARISON", metrics_df)

    # 4. Fairness audit of the deployed model (XGBoost).
    fairness_df = fairness_by_group(
        y_te, p_xgb, g_te, cfg["fairness"]["group_columns"]
    )
    print_table("FAIRNESS AUDIT (XGBoost, AUROC per subgroup)", fairness_df)

    # 5. Explanations and calibration plot.
    figures_dir = Path(cfg["paths"]["figures_dir"])
    shap_path = save_shap_summary(
        xgb, xt_te, feature_names,
        figures_dir / "shap_summary.png",
        sample_size=cfg["explain"]["sample_size"],
    )
    save_calibration_plot(calibration, figures_dir / "calibration.png")

    # 6. Save metrics (missing AUROCs as null, not NaN) and the fitted pipeline.
    out = {
        "metrics": results,
        "uncertainty": uncertainty,
        "fairness": fairness_df.astype(object).where(fairness_df.notna(), None).to_dict(orient="records"),
        "n_train": len(x_tr),
        "n_test": len(x_te),
    }
    metrics_file = Path(cfg["paths"]["metrics_file"])
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    model_file = Path(cfg["paths"]["model_file"])
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(xgb_pipe, model_file)
    print(f"Saved model pipeline to {model_file}")

    print(f"\nSaved metrics to {metrics_file}")
    print(f"Saved figures to {figures_dir}/ (shap_summary.png, calibration.png)")
    print(f"SHAP summary: {shap_path}")


if __name__ == "__main__":
    main()
