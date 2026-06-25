import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay,
    roc_auc_score
)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# =============================================================================
# 1. მონაცემთა ნაკრების შექმნა (ხელოვნური, რეალისტური მონაცემები)
#    თემა: ვიწინასწარმეტყველოთ, ჩააბარებს თუ არა სტუდენტი კურსს (passed: 1/0).
# =============================================================================
def generate_dataset(n=1500, path="students.csv"):
    rng = np.random.default_rng(RANDOM_STATE)

    # ----- რიცხვითი მახასიათებლები -----
    study_hours = np.clip(rng.normal(12, 5, n), 0, 40)          # სწავლის საათები კვირაში
    attendance = np.clip(rng.normal(80, 15, n), 30, 100)        # დასწრება (%)
    previous_gpa = np.clip(rng.normal(2.8, 0.7, n), 0, 4)       # წინა GPA (0-4)
    sleep_hours = np.clip(rng.normal(7, 1.3, n), 3, 11)         # ძილის საათები
    age = rng.integers(17, 30, n).astype(float)                 # ასაკი
    absences = np.clip(rng.poisson(5, n), 0, 40).astype(float)  # გაცდენების რაოდენობა

    # ----- კატეგორიული მახასიათებლები -----
    gender = rng.choice(["Male", "Female"], n)
    part_time_job = rng.choice(["Yes", "No"], n, p=[0.35, 0.65])
    internet_access = rng.choice(["Yes", "No"], n, p=[0.85, 0.15])
    extracurricular = rng.choice(["Yes", "No"], n, p=[0.4, 0.6])
    parental_education = rng.choice(
        ["High School", "Bachelor", "Master", "PhD"], n, p=[0.45, 0.35, 0.15, 0.05]
    )

    # ----- სამიზნე ცვლადის ლოგიკა (ფარული "ქულა" + ხმაური) -----
    edu_map = {"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3}
    edu_num = np.array([edu_map[e] for e in parental_education])

    latent = (
        0.10 * study_hours +
        0.045 * attendance +
        1.30 * previous_gpa +
        0.15 * sleep_hours +
        0.25 * (internet_access == "Yes") +
        0.20 * (extracurricular == "Yes") +
        0.15 * edu_num -
        0.12 * absences -
        0.30 * (part_time_job == "Yes")
    )
    latent = latent - latent.mean()                     # ცენტრირება
    prob = 1 / (1 + np.exp(-latent))                    # სიგმოიდი -> ალბათობა
    passed = rng.binomial(1, prob)                      # 1 = ჩააბარა, 0 = ვერ ჩააბარა

    df = pd.DataFrame({
        "study_hours_per_week": study_hours.round(1),
        "attendance_rate": attendance.round(1),
        "previous_gpa": previous_gpa.round(2),
        "sleep_hours": sleep_hours.round(1),
        "age": age,
        "absences": absences,
        "gender": gender,
        "part_time_job": part_time_job,
        "internet_access": internet_access,
        "extracurricular": extracurricular,
        "parental_education": parental_education,
        "passed": passed,
    })

    # ----- ხელოვნურად შევიტანოთ გამოტოვებული მნიშვნელობები (NaN) -----
    # რათა ვაჩვენოთ მათი დამუშავება (imputation).
    for col, frac in [("previous_gpa", 0.06), ("sleep_hours", 0.05),
                      ("parental_education", 0.04)]:
        idx = rng.choice(df.index, size=int(frac * n), replace=False)
        df.loc[idx, col] = np.nan

    df.to_csv(path, index=False)
    return df


# =============================================================================
# დამხმარე ფუნქცია: მოდელის შეფასება
# =============================================================================
def evaluate(name, y_true, y_pred, y_proba=None):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba) if y_proba is not None else np.nan

    print(f"\n----- {name} -----")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    if y_proba is not None:
        print(f"ROC-AUC  : {auc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=["ვერ ჩააბარა (0)", "ჩააბარა (1)"]))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred))

    return {"model": name, "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "roc_auc": auc}


def main():
    # =========================================================================
    # 1. მონაცემების შექმნა / წაკითხვა
    # =========================================================================
    df = generate_dataset()
    print("=" * 70)
    print("მონაცემთა ნაკრები შეიქმნა და შეინახა ფაილში: students.csv")
    print("=" * 70)
    print(f"\nფორმა (rows, cols): {df.shape}")
    print("\nპირველი 5 ჩანაწერი:")
    print(df.head())
    print("\nსამიზნე ცვლადის განაწილება (passed):")
    print(df["passed"].value_counts())
    print("\nგამოტოვებული მნიშვნელობები სვეტების მიხედვით:")
    print(df.isna().sum())

    # =========================================================================
    # 2. მონაცემების მომზადება + 3. სასწავლო/სატესტო დაყოფა
    # =========================================================================
    target = "passed"
    X = df.drop(columns=[target])
    y = df[target]

    numeric_features = ["study_hours_per_week", "attendance_rate", "previous_gpa",
                        "sleep_hours", "age", "absences"]
    categorical_features = ["gender", "part_time_job", "internet_access",
                            "extracurricular", "parental_education"]

    # რიცხვითი სვეტები: გამოტოვებულის შევსება მედიანით + სტანდარტიზაცია
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # კატეგორიული სვეტები: გამოტოვებულის შევსება ყველაზე ხშირი მნიშვნელობით + One-Hot კოდირება
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features),
    ])

    # 3. დაყოფა: 80% სასწავლო, 20% სატესტო (stratify ინარჩუნებს კლასების პროპორციას)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print("\n" + "=" * 70)
    print(f"სასწავლო ნაკრები: {X_train.shape[0]} ჩანაწერი")
    print(f"სატესტო ნაკრები : {X_test.shape[0]} ჩანაწერი")
    print("=" * 70)

    # =========================================================================
    # 4. Random Forest მოდელი
    # =========================================================================
    rf = Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        )),
    ])
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_proba = rf.predict_proba(X_test)[:, 1]
    rf_metrics = evaluate("Random Forest", y_test, rf_pred, rf_proba)

    # =========================================================================
    # 5. Logistic Regression მოდელი (არჩეული მეორე მოდელი)
    # =========================================================================
    lr = Pipeline(steps=[
        ("prep", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)
    lr_proba = lr.predict_proba(X_test)[:, 1]
    lr_metrics = evaluate("Logistic Regression", y_test, lr_pred, lr_proba)

    # =========================================================================
    # 6-7. შედარება + ვიზუალიზაცია
    # =========================================================================
    results = pd.DataFrame([rf_metrics, lr_metrics]).set_index("model")
    print("\n" + "=" * 70)
    print("ორი მოდელის შედარება:")
    print("=" * 70)
    print(results.round(4))

    best = results["f1"].idxmax()
    print(f"\n>>> F1-score-ის მიხედვით საუკეთესო მოდელია: {best}")

    # --- Confusion matrix-ების შენახვა სურათად ---
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ConfusionMatrixDisplay(confusion_matrix(y_test, rf_pred),
                           display_labels=["0", "1"]).plot(ax=axes[0], colorbar=False)
    axes[0].set_title("Random Forest")
    ConfusionMatrixDisplay(confusion_matrix(y_test, lr_pred),
                           display_labels=["0", "1"]).plot(ax=axes[1], colorbar=False)
    axes[1].set_title("Logistic Regression")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=120)
    print("\nConfusion matrix-ები შენახულია ფაილში: confusion_matrices.png")

    # --- მეტრიკების შედარების სვეტოვანი დიაგრამა ---
    ax = results[["accuracy", "precision", "recall", "f1"]].plot(
        kind="bar", figsize=(9, 5), rot=0
    )
    ax.set_ylim(0, 1)
    ax.set_title("მოდელების შედარება მეტრიკების მიხედვით")
    ax.set_ylabel("მნიშვნელობა")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("metrics_comparison.png", dpi=120)
    print("მეტრიკების შედარების დიაგრამა შენახულია: metrics_comparison.png")

    # --- Random Forest-ის მახასიათებლების მნიშვნელოვნება ---
    feat_names = (numeric_features +
                  list(rf.named_steps["prep"]
                       .named_transformers_["cat"]
                       .named_steps["encoder"]
                       .get_feature_names_out(categorical_features)))
    importances = rf.named_steps["clf"].feature_importances_
    imp = pd.Series(importances, index=feat_names).sort_values(ascending=True)
    plt.figure(figsize=(8, 6))
    imp.plot(kind="barh")
    plt.title("Random Forest — მახასიათებლების მნიშვნელოვნება")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=120)
    print("მახასიათებლების მნიშვნელოვნება შენახულია: feature_importance.png")

    print("\nმზადაა. ყველა შედეგი დაიბეჭდა და სურათები შეინახა.")


if __name__ == "__main__":
    main()