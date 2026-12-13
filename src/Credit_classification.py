import json
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from lightgbm import LGBMClassifier
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from xgboost import XGBClassifier


DATA_DIR = Path("/data")
DATA_FILE = DATA_DIR / "cs-training.csv"

MODEL = "Qwen/Qwen3-8B"
BATCH = 32
SEED = 0
EVAL_POS = 2000
EVAL_NEG = 2000
USE_ALL_ROWS = False

TARGET = "SeriousDlqin2yrs"
LATE = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
CAP_COLS = [
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
] + LATE

NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "revolving credit utilization (ratio)",
    "age": "age (years)",
    "NumberOfTime30-59DaysPastDueNotWorse": "times 30-59 days past due in the last 2 years",
    "DebtRatio": "debt ratio (monthly debt payments / monthly gross income)",
    "MonthlyIncome": "monthly income (USD)",
    "NumberOfOpenCreditLinesAndLoans": "number of open loans and credit lines",
    "NumberOfTimes90DaysLate": "times 90 or more days late",
    "NumberRealEstateLoansOrLines": "number of real estate loans or lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "times 60-89 days past due in the last 2 years",
}
LLM_COLS = list(NAMES)

MASK = {
    "MonthlyIncome": "income_missing",
    "DebtRatio": "debtratio_invalid",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_sentinal",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_sentinal",
    "NumberOfTimes90DaysLate": "late_sentinal",
}


class _Tee:
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        written = self.stream.write(text)
        self.log_file.write(text)
        if "\n" in text or "\r" in text:
            self.log_file.flush()
        return written

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@contextmanager
def tee_output(log_path):
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with log_path.open("w", encoding="utf-8", buffering=1) as log_file:
        sys.stdout = _Tee(original_stdout, log_file)
        sys.stderr = _Tee(original_stderr, log_file)
        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


class Cleaner:
    def fit(self, dataframe):
        prepared = self._flags_and_nans(dataframe)
        self.caps = {column: prepared[column].quantile(0.995) for column in CAP_COLS}
        self.caps["RevolvingUtilizationOfUnsecuredLines"] = prepared[
            "RevolvingUtilizationOfUnsecuredLines"
        ].quantile(0.99)
        self.medians = prepared.drop(columns=TARGET).median()
        return self

    def _flags_and_nans(self, dataframe):
        prepared = dataframe.copy()
        prepared["late_sentinal"] = prepared[LATE].isin([96, 98]).any(axis=1).astype(int)
        prepared[LATE] = prepared[LATE].replace({96: np.nan, 98: np.nan})
        prepared["income_missing"] = prepared["MonthlyIncome"].isna().astype(int)
        prepared["dependents_missing"] = prepared["NumberOfDependents"].isna().astype(int)
        prepared["util_gt1"] = (
            prepared["RevolvingUtilizationOfUnsecuredLines"] > 1
        ).astype(int)
        prepared.loc[prepared["age"] < 18, "age"] = np.nan

        invalid_debt_ratio = prepared["MonthlyIncome"].isna() | (
            prepared["MonthlyIncome"] == 0
        )
        prepared["debtratio_invalid"] = invalid_debt_ratio.astype(int)
        prepared.loc[invalid_debt_ratio, "DebtRatio"] = np.nan
        return prepared

    def transform(self, dataframe):
        prepared = self._flags_and_nans(dataframe)
        for column, cap in self.caps.items():
            prepared[column] = prepared[column].clip(upper=cap)

        features = [column for column in prepared.columns if column != TARGET]
        prepared[features] = prepared[features].fillna(self.medians)
        return prepared


def load_and_prepare_data():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"Training CSV not found: {DATA_FILE}")

    dataframe = pd.read_csv(DATA_FILE)
    if "Unnamed: 0" in dataframe.columns:
        dataframe = dataframe.drop(columns=["Unnamed: 0"])
    dataframe = dataframe.drop_duplicates()

    if TARGET not in dataframe.columns:
        raise ValueError(f"Required target column {TARGET!r} is missing from {DATA_FILE}")

    train_df, test_df = train_test_split(
        dataframe,
        test_size=0.3,
        train_size=0.7,
        random_state=42,
        stratify=dataframe[TARGET],
    )
    cleaner = Cleaner().fit(train_df)
    train_clean = cleaner.transform(train_df)
    test_clean = cleaner.transform(test_df)
    return train_clean, test_clean


def make_eval_set(test_clean):
    if USE_ALL_ROWS:
        return test_clean.copy()

    eval_pos = test_clean[test_clean[TARGET] == 1].sample(
        n=min(EVAL_POS, int((test_clean[TARGET] == 1).sum())),
        random_state=SEED,
    )
    eval_neg = test_clean[test_clean[TARGET] == 0].sample(
        n=min(EVAL_NEG, int((test_clean[TARGET] == 0).sum())),
        random_state=SEED,
    )
    return pd.concat([eval_pos, eval_neg]).sample(frac=1, random_state=SEED)


def draw(pool, n, seed, min_pos=3):
    if n >= len(pool):
        return pool

    positives = pool[pool[TARGET] == 1]
    negatives = pool[pool[TARGET] == 0]
    n_pos = max(min_pos, round(n * len(positives) / len(pool)))
    n_pos = min(n_pos, n, len(positives))
    n_neg = n - n_pos
    return pd.concat(
        [
            positives.sample(n=n_pos, random_state=seed),
            negatives.sample(n=n_neg, random_state=seed),
        ]
    )


def make_models(n):
    quantile_transformer = lambda: QuantileTransformer(
        n_quantiles=min(1000, n),
        output_distribution="normal",
    )
    return {
        "LogReg": make_pipeline(
            quantile_transformer(),
            LogisticRegression(max_iter=2000),
        ),
        "kNN": make_pipeline(
            quantile_transformer(),
            KNeighborsClassifier(n_neighbors=min(25, n)),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=min(3, max(1, n // 10)),
            n_jobs=-1,
            random_state=0,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=0,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=15,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            min_child_samples=min(20, max(2, n // 10)),
            verbose=-1,
            n_jobs=-1,
            random_state=0,
        ),
    }


def run_classical_baselines(train_clean, eval_df, output_dir):
    n_total = len(train_clean)
    grid = [
        (10, 10),
        (25, 10),
        (50, 10),
        (100, 10),
        (250, 10),
        (1000, 10),
        (int(0.05 * n_total), 5),
        (int(0.15 * n_total), 3),
        (int(0.25 * n_total), 3),
        (int(0.5 * n_total), 3),
        (n_total, 1),
    ]
    features = [column for column in train_clean.columns if column != TARGET]
    y_true = eval_df[TARGET].to_numpy()
    records = []

    for n, n_draws in grid:
        for seed in range(n_draws):
            train_sample = draw(train_clean, n, seed)
            for name, classifier in make_models(len(train_sample)).items():
                classifier.fit(train_sample[features], train_sample[TARGET])
                scores = classifier.predict_proba(eval_df[features])[:, 1]
                predictions = (scores >= 0.5).astype(int)
                tn, fp, fn, tp = confusion_matrix(
                    y_true, predictions, labels=[0, 1]
                ).ravel()
                records.append(
                    {
                        "n": len(train_sample),
                        "seed": seed,
                        "model": name,
                        "auroc": roc_auc_score(y_true, scores),
                        "f1": f1_score(y_true, predictions, zero_division=0),
                        "tn": tn,
                        "fp": fp,
                        "fn": fn,
                        "tp": tp,
                    }
                )
        print("Completed classical models for training size", n)

    runs = pd.DataFrame(records)
    summary = (
        runs.groupby(["n", "model"])["auroc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    f1_summary = runs.groupby(["n", "model"])["f1"].mean().reset_index()
    confusion_summary = (
        runs.groupby(["n", "model"])[["tn", "fp", "fn", "tp"]]
        .mean()
        .reset_index()
    )

    runs.to_csv(output_dir / "classical_model_runs.csv", index=False)
    summary.to_csv(output_dir / "classical_auroc_summary.csv", index=False)
    f1_summary.to_csv(output_dir / "classical_f1_summary.csv", index=False)
    confusion_summary.to_csv(
        output_dir / "classical_confusion_summary.csv",
        index=False,
    )
    return runs, summary, f1_summary, confusion_summary


def valid(group, column):
    if column in MASK:
        return group.loc[group[MASK[column]] == 0, column]
    return group[column]


def stats_text(train_sample, condition):
    lines = []
    groups = [
        ("defaulted (serious delinquency within 2 years)", train_sample[train_sample[TARGET] == 1]),
        ("did not default", train_sample[train_sample[TARGET] == 0]),
    ]
    for title, group in groups:
        lines.append(f"{title} (n={len(group)}):")
        for index, column in enumerate(LLM_COLS):
            values = valid(group, column)
            name = NAMES[column] if condition == "named" else f"feature {index + 1}"
            lines.append(
                f"  {name}: mean={values.mean():.2f}, std={values.std(ddof=0):.2f}, "
                f"median={values.median():.2f}, min={values.min():.2f}, "
                f"max={values.max():.2f}"
            )
    return "\n".join(lines)


def format_value(row, column):
    if column == "MonthlyIncome" and row["income_missing"] == 1:
        return "unknown"
    if column == "DebtRatio" and row["debtratio_invalid"] == 1:
        return "unknown"
    if column == "age" or column.startswith("Number"):
        return str(int(row[column]))
    if column == "MonthlyIncome":
        return str(int(round(row[column])))
    return f"{row[column]:.2f}"


def build_system(default_letter, condition):
    other_letter = "B" if default_letter == "A" else "A"
    return (
        "You are a credit risk analyst. You will be shown a borrower's profile. "
        "Decide which outcome is more likely over the next two years.\n"
        f"Option {default_letter}: the borrower experiences serious delinquency "
        "(90 days or more past due).\n"
        f"Option {other_letter}: the borrower does not.\n"
        "Answer with the single letter of the more likely option."
    )


def build_stats_system(stats, default_letter):
    other_letter = "B" if default_letter == "A" else "A"
    return (
        "You are a credit risk analyst. Below are statistics of reference borrowers "
        f"for each outcome.\n\n{stats}\n\n"
        f"Option {default_letter}: the borrower experiences serious delinquency "
        "(90 days or more past due) within two years.\n"
        f"Option {other_letter}: the borrower does not.\n"
        "Given a new borrower, answer with the single letter of the more likely option."
    )


def build_user(row, condition):
    columns = [
        column
        for column in LLM_COLS
    ]
    lines = [
        f"- {NAMES[column] if condition == 'named' else f'feature {index + 1}'}: "
        f"{format_value(row, column)}"
        for index, column in enumerate(columns)
    ]
    return "Borrower profile:\n" + "\n".join(lines) + "\n\nWhich option is more likely?"


def build_prompt(tokenizer, system, user):
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return prompt + "Answer: **"


@torch.no_grad()
def p_default(rows, tokenizer, model, letter_ids, default_letter, condition):
    system = build_system(default_letter, condition)
    probabilities = []
    rows = list(rows)
    for start in tqdm(
        range(0, len(rows), BATCH),
        desc=f"{condition}, default={default_letter}",
        file=sys.stderr,
    ):
        prompts = [
            build_prompt(tokenizer, system, build_user(row, condition))
            for row in rows[start : start + BATCH]
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        logits = model(**encoded, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        two_options = torch.softmax(logits[:, letter_ids].float(), dim=-1).cpu().numpy()
        probabilities.append(
            two_options[:, 0] if default_letter == "A" else two_options[:, 1]
        )
        del encoded, logits, two_options

    return np.concatenate(probabilities)


@torch.no_grad()
def p_default_with_stats(
    rows,
    stats,
    tokenizer,
    model,
    letter_ids,
    default_letter,
    condition,
    run_desc,
    progress_bar,
):
    system = build_stats_system(stats, default_letter)
    probabilities = []
    rows = list(rows)
    progress_bar.set_description(run_desc)
    for start in range(0, len(rows), BATCH):
        prompts = [
            build_prompt(tokenizer, system, build_user(row, condition))
            for row in rows[start : start + BATCH]
        ]
        encoded = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        logits = model(**encoded, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        two_options = torch.softmax(logits[:, letter_ids].float(), dim=-1).cpu().numpy()
        probabilities.append(
            two_options[:, 0] if default_letter == "A" else two_options[:, 1]
        )
        del encoded, logits, two_options
        progress_bar.update(1)

    return np.concatenate(probabilities)


def logodds(probabilities, eps=1e-6):
    clipped = np.clip(probabilities, eps, 1 - eps)
    return np.log(clipped / (1 - clipped))


def metric_record(y_true, scores, threshold):
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "auroc": roc_auc_score(y_true, scores),
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def run_zero_shot(eval_df, tokenizer, model, letter_ids, output_dir):
    rows = [row for _, row in eval_df.iterrows()]
    y_true = eval_df[TARGET].to_numpy()
    predictions = eval_df.copy()
    predictions.insert(0, "source_index", eval_df.index)
    records = []

    for condition in ["named", "anon_features"]:
        p_a = p_default(rows, tokenizer, model, letter_ids, "A", condition)
        p_b = p_default(rows, tokenizer, model, letter_ids, "B", condition)
        score = (logodds(p_a) + logodds(p_b)) / 2
        metrics = metric_record(y_true, score, threshold=0.0)
        records.append({"condition": condition, **metrics})
        predictions[f"p_default_{condition}_A"] = p_a
        predictions[f"p_default_{condition}_B"] = p_b
        predictions[f"score_logodds_{condition}"] = score

        print(
            f"{condition} zero-shot AUROC={metrics['auroc']:.3f} "
            f"F1={metrics['f1']:.3f}"
        )
        print(
            "Confusion matrix [[TN, FP], [FN, TP]]:\n",
            np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]),
        )

    predictions.to_csv(output_dir / "zero_shot_predictions.csv", index=False)
    summary = pd.DataFrame(records)
    summary.to_csv(output_dir / "zero_shot_summary.csv", index=False)
    return summary


def run_train_stats(eval_df, train_clean, tokenizer, model, letter_ids, output_dir):
    eval_rows = [row for _, row in eval_df.iterrows()]
    y_true = eval_df[TARGET].to_numpy()
    n_total = len(train_clean)
    llm_grid = [(10, 3), (100, 3), (1000, 3), (n_total, 1)]
    conditions = ["named"]
    runs = []
    prediction_frames = []

    llm_runs = [
        (n, seed, condition)
        for n, n_draws in llm_grid
        for seed in range(n_draws)
        for condition in conditions
    ]

    run_progress = tqdm(
        llm_runs,
        desc="LLM train-stat runs",
        position=0,
        leave=True,
        file=sys.stderr,
    )
    batches_per_pass = (len(eval_rows) + BATCH - 1) // BATCH
    for run_index, (n, seed, condition) in enumerate(run_progress):
        train_sample = draw(train_clean, n, seed)
        stats = stats_text(train_sample, condition)
        run_desc = f"n={n}, seed={seed}"
        with tqdm(
            total=2 * batches_per_pass,
            desc=run_desc,
            position=run_index + 1,
            leave=True,
            unit="batch",
            file=sys.stderr,
        ) as progress_bar:
            p_a = p_default_with_stats(
                eval_rows,
                stats,
                tokenizer,
                model,
                letter_ids,
                "A",
                condition,
                run_desc + " | A",
                progress_bar,
            )
            p_b = p_default_with_stats(
                eval_rows,
                stats,
                tokenizer,
                model,
                letter_ids,
                "B",
                condition,
                run_desc + " | B",
                progress_bar,
            )
        score = (logodds(p_a) + logodds(p_b)) / 2
        metrics = metric_record(y_true, score, threshold=0.0)
        runs.append(
            {
                "n": len(train_sample),
                "seed": seed,
                "condition": condition,
                **metrics,
            }
        )

        run_predictions = pd.DataFrame(
            {
                "source_index": eval_df.index.to_numpy(),
                TARGET: y_true,
                "n": len(train_sample),
                "seed": seed,
                "condition": condition,
                "p_default_A": p_a,
                "p_default_B": p_b,
                "score_logodds_avg": score,
                "prediction": (score >= 0.0).astype(int),
            }
        )
        prediction_frames.append(run_predictions)
        print(
            f"{len(train_sample)} {seed} {condition} "
            f"AUROC={metrics['auroc']:.3f} F1={metrics['f1']:.3f}"
        )

    runs_df = pd.DataFrame(runs)
    predictions_df = pd.concat(prediction_frames, ignore_index=True)
    summary = (
        runs_df.groupby(["condition", "n"])["auroc"]
        .agg(["mean", "std"])
        .reset_index()
    )
    f1_summary = (
        runs_df.groupby(["condition", "n"])["f1"]
        .agg(["mean", "std"])
        .reset_index()
    )
    confusion_summary = (
        runs_df.groupby(["condition", "n"])[["tn", "fp", "fn", "tp"]]
        .mean()
        .reset_index()
    )

    runs_df.to_csv(output_dir / "train_stats_llm_runs.csv", index=False)
    predictions_df.to_csv(
        output_dir / "train_stats_llm_predictions.csv",
        index=False,
    )
    summary.to_csv(output_dir / "train_stats_llm_auroc_summary.csv", index=False)
    f1_summary.to_csv(output_dir / "train_stats_llm_f1_summary.csv", index=False)
    confusion_summary.to_csv(
        output_dir / "train_stats_llm_confusion_summary.csv",
        index=False,
    )
    return runs_df, summary, f1_summary, confusion_summary


def save_auroc_plot(classical_summary, zero_shot_summary, train_stats_summary, path):
    figure, axis = plt.subplots(figsize=(8, 5))

    for name, group in classical_summary.groupby("model"):
        axis.plot(
            group["n"],
            group["mean"],
            marker="o",
            ms=3,
            label=name,
        )

    for _, row in train_stats_summary.iterrows():
        axis.errorbar(
            row["n"],
            row["mean"],
            yerr=0 if pd.isna(row["std"]) else row["std"],
            marker="s",
            ls="-",
            lw=2,
            color="black" if row["condition"] == "named" else "gray",
            label=f"Qwen3 + train stats ({row['condition']}, n={int(row['n'])})",
        )

    for _, row in zero_shot_summary.iterrows():
        axis.axhline(
            row["auroc"],
            ls="--",
            lw=1,
            color="black" if row["condition"] == "named" else "gray",
            label=f"zero-shot ({row['condition']})",
        )

    axis.axhline(0.5, color="lightgray", lw=0.8)
    axis.set_xscale("log")
    axis.set_xlabel("training rows")
    axis.set_ylabel("AUROC (eval rows)")
    axis.legend(fontsize=7, ncol=2)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main():
    train_clean, test_clean = load_and_prepare_data()
    eval_df = make_eval_set(test_clean)

    model_slug = MODEL.replace("/", "_").replace(":", "_")
    output_dir = DATA_DIR / f"credit_logits_{len(eval_df)}_{model_slug}"
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "run.log"

    with tee_output(log_path):
        print("Training CSV:", DATA_FILE)
        print("Train rows:", len(train_clean))
        print("Test rows:", len(test_clean))
        print("Evaluation rows:", len(eval_df))
        print("Using all test rows:", USE_ALL_ROWS)
        print("Model:", MODEL)
        print("Output directory:", output_dir)

        config = {
            "data_file": str(DATA_FILE),
            "model": MODEL,
            "batch_size": BATCH,
            "seed": SEED,
            "eval_positive_rows": EVAL_POS,
            "eval_negative_rows": EVAL_NEG,
            "use_all_rows": USE_ALL_ROWS,
            "train_rows": len(train_clean),
            "test_rows": len(test_clean),
            "eval_rows": len(eval_df),
        }
        with (output_dir / "run_config.json").open("w", encoding="utf-8") as file:
            json.dump(config, file, indent=2)

        print("Running classical baselines...")
        _, classical_summary, _, _ = run_classical_baselines(
            train_clean,
            eval_df,
            output_dir,
        )

        print("Loading tokenizer and model...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            MODEL,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        letter_ids = [
            tokenizer.encode(letter, add_special_tokens=False)[0]
            for letter in "AB"
        ]
        if any(len(tokenizer.encode(letter, add_special_tokens=False)) != 1 for letter in "AB"):
            raise ValueError("Expected A and B to each be a single tokenizer token.")
        print("Letter token IDs:", letter_ids)
        print("Model device:", model.device)
        print("Model device map:", getattr(model, "hf_device_map", "unavailable"))

        print("Running zero-shot inference...")
        zero_shot_summary = run_zero_shot(
            eval_df,
            tokenizer,
            model,
            letter_ids,
            output_dir,
        )

        print("Running train-stat inference...")
        _, train_stats_summary, _, _ = run_train_stats(
            eval_df,
            train_clean,
            tokenizer,
            model,
            letter_ids,
            output_dir,
        )

        plot_path = output_dir / "credit_auroc_comparison.png"
        save_auroc_plot(
            classical_summary,
            zero_shot_summary,
            train_stats_summary,
            plot_path,
        )
        print("Saved AUROC plot:", plot_path)
        print("All outputs saved under:", output_dir)


if __name__ == "__main__":
    main()