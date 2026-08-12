'''
Bu projedeki amacım:işlediğim şuana kadarki supirvised learning yaklaşımlarını
küçük ve anlaşılır sınıflandırma projesi üzerinden uygulamak.Veri okuma veya veri
oluşturma, temel veri ön işleme, öznitelik üretme, train-validation-test bölme, model eğitimi
ve sınıflandırma metrikleriyle ilgili tecrübe edineceğim.

 neler yapıcağım:
 -gerekli kütüphanleri içeri aktarma
 -python ile veri seti oluşturucam içerinde 200 tane row
 bulunucak ve bunlardaki columns ise yaş, gelir, abonelik_suresi, destek_talebi_sayisi,
 şehir, üyelik_tipi, churn(0-1)
 -Veri setini pandas DataFrame olarak hazırlacak ve CSV dosyasından okuyacağım.
 -Veri setinin ilk satırlarını, satır-sütun sayısını ve hedef değişken dağılımını inceleceğim.
 -Eksik değer kontrolü yapcak varsa gerektiği gibi dolduracağım
 -target ve feature değişkenleri tanımlama
 -eğitim ve test veri setlerinin oluşturulması
 -model sınıflarının oluşturulması(ağaçlar random forrest ve decesion tree)
 -eğitimin yapılıp test ile tahmin yapılması
 -metriklerle değerlendirme
 -kullanılan ağaç algoritmaları için confusion matrix yapılması
 -karar ağacındaki feature importance ye bakılması
 -karar ağaacının görselleştirlmesi
 -ardından svm ve lasso regression kullanacağım
 -svm in karar vermesini görselleştirmeye çalışacağım
 - bütün modellerin başarılarının değerlendirilmesi

 Kurumlumlar
 pip install matplotlib sckit-learn seaborn

'''
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Matplotlib ayarı, matplotlib import edilmeden önce yapılmalıdır.
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "churn_matplotlib_cache")
)

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.preprocessing import PolynomialFeatures
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

RANDOM_STATE = 42
# This funcition given up the path
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "musteri_churn_200.csv"
OUTPUT_DIR = BASE_DIR / "output"


# I am writing a sigmoid function
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


# I am writing the function that generates 200 items from the dataset.
def dataset_create(n_row: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)

    age = rng.integers(18, 71, size=n_row)
    center = rng.choice(
        ["Malatya", "Elazığ", "Diyarbakır", "Tunceli", "Antalya"],
        size=n_row,
        p=[0.30, 0.23, 0.18, 0.16, 0.13],
    )
    membership_type = rng.choice(
        ["Temel", "Standart", "Premium", "Diamond"],
        size=n_row,
        p=[0.34, 0.32, 0.18, 0.16],
    )
    membership_type_income = pd.Series(membership_type).map(
        {"Temel": 0, "Standart": 10_000, "Premium": 24_000, "Diamond": 30_000}
    ).to_numpy()
    center_income_contribution = pd.Series(center).map(
        {"Malatya": 12_000, "Diyarbakır": 7_000, "Antalya": 6_000, "Tunceli": 4_000, "Elazığ": 3_000}
    ).to_numpy()
    retired_income_decrease = np.where(age >= 60, 20_000, 0)
    age_income_contribution = np.where(
        age < 60,
        age * 500,
        0
    )
    subscription_period = rng.integers(1, 73, size=n_row).astype(float)
    income = (
            8_000
            + age_income_contribution
            + center_income_contribution
            + membership_type_income
            - retired_income_decrease
            + rng.normal(0, 9_000, size=n_row)
    )
    income = np.clip(income, 18_000, 150_000).round(0)
    support_request_count = rng.poisson(
        lam=np.where(membership_type == "Temel", 1.0, np.where(membership_type == "Standart", 2.7, 1.9))
    )
    support_request_count = np.clip(support_request_count, 0, 8)

    # Churn not just create random; changers understang relavant
    churn_score = (
            + 0.02 * support_request_count
            + 0.10 * (support_request_count >= 5)
            - 0.032 * subscription_period
            + 0.067 * (subscription_period >= 10)
            - 0.000000009 * (income - 70_000)
            + 0.09 * (membership_type == "Temel")
            - 0.18 * (membership_type == "Premium")
            - 0.10 * ((age < 20) | (age > 60))
            + 0.15 * ((center == "Elazığ") | (center == "Antalya"))
            + rng.normal(0, 0.30, size=n_row)
            - rng.normal(0, 0.30, size=n_row)
    )
    churn_possibility = sigmoid(churn_score)
    churn = rng.binomial(1, churn_possibility)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "subscription_period": subscription_period,
            "support_request_count": support_request_count,
            "center": center,
            "membership_type": membership_type,
            "churn": churn,
        }
    )
    # Missing variable create
    missing_plan = {
        "income": 8,
        "subscription_period": 6,
        "center": 5,
        "membership_type": 4,
    }
    used_indexs: set[int] = set()

    for column, count in missing_plan.items():
        suitable = np.array(
            [index for index in df.index if index not in used_indexs]
        )

        chosen = rng.choice(
            suitable,
            size=count,
            replace=False
        )

        df.loc[chosen, column] = np.nan
        used_indexs.update(chosen.tolist())

    output_path = Path(__file__).resolve().parent / "output.csv"

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Veri seti kaydedildi: {output_path}")

    return df


# df = dataset_create(n_row=200) I ran this term once.
if __name__ == "__main__":
    df = pd.read_csv("output.csv")
    """ 
    # Veri setinin ilk satırlarını, satır-sütun sayısını ve hedef değişken dağılımını inceleceğim.
    print(df.head().to_string())
    print(df.info(verbose=True))
    print(df.shape)
    print(df.describe(include="all"))
    print(df.isnull().sum())
  """
    categorical_columns = [
        "membership_type",
        "center",
        "churn"
    ]
"""
    print(df["membership_type"].value_counts())
    print(df["center"].value_counts())
    print(df["churn"].value_counts())
"""
numeric_columns = [
    "age",
    "subscription_period",
    "income",
    "support_request_count",
]
"""
df[numeric_columns].hist(
    bins=20,
    figsize=(12, 8)
)

plt.tight_layout()
plt.show()
"""
# Eksik doldurma, one-hot encoding
df_dropna = df.dropna()  # eksik veri çıkart
print(f"Eksik veriler gittikten sonra:{df_dropna.shape}")
print(df_dropna.to_string())

df_filled = df_dropna.copy()
# numerical rows fill the median
for column in numeric_columns:
    median_variable = df_filled[column].median()
    df_filled[column] = df_filled[column].fillna(median_variable)

for column in categorical_columns:
    df_filled[column].fillna(df_filled[column].mode()[0])

print(f"eksik veriler doldurulduktan sonra {df_filled.shape}")

# Aykırı değerlerin incelenmesi
outlier_variable_masked = pd.Series(False, index=df_filled.index)
for column in numeric_columns:
    q1 = df_filled[column].quantile(0.25)
    q3 = df_filled[column].quantile(0.75)

    iqr = q3 - q1

    bottom_bound = q1 - 1.5 * iqr
    top_bound = q3 + 1.5 * iqr

    column_masked = (
            (df_filled[column] < bottom_bound) | (df_filled[column] > top_bound)
    )

    outlier_variable_masked = outlier_variable_masked | column_masked

    print(f"aykiri deger sayısı:{column_masked.sum()}")

    if column_masked.any():
        print(f"Aykiri degerler: \n{df_filled.loc[column_masked, column]}")

print(f"En az bir aykırı değer içeren satırlar \n{df_filled.loc[outlier_variable_masked]}")

# aykırı değer içeren satırları veri setinden çıkartalım
df_clean = df_filled.loc[~outlier_variable_masked].copy()
df_clean.reset_index(drop=True, inplace=True)

print(f"Aykırı değerler çıktıktan sonra \n{df_clean}")

# ordinal encoding ve one-hot encoding
from sklearn.preprocessing import OrdinalEncoder

encoder = OrdinalEncoder(
    categories=[["Temel", "Standart", "Premium", "Diamond"]]
)

df_clean[["membership_type"]] = encoder.fit_transform(
    df_clean[["membership_type"]]
)
print(df_clean[["membership_type"]].head())

onehot_encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown="ignore"
)
center_encoded = onehot_encoder.fit_transform(
    df_clean[["center"]]
)
center_columns = onehot_encoder.get_feature_names_out(["center"])
center_encoded_df = pd.DataFrame(
    center_encoded,
    columns=center_columns,
    index=df_clean.index
)

df_clean = pd.concat(
    [df_clean.drop(columns=["center"]), center_encoded_df],
    axis=1
)

print(df_clean.head())

# feature and target to separate
X=df_clean.drop(columns=["churn"])
y=df_clean["churn"]

#train test spilt
Xtrain,Xtest,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#Decesion tree algoritmh
decision_tree = DecisionTreeClassifier(
    max_depth=6,
    random_state=42
)

decision_tree.fit(Xtrain, y_train)

y_pred_dt = decision_tree.predict(Xtest)

print("DECISION TREE")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_dt))

#RandomForrest algoritmh
random_forest = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

random_forest.fit(Xtrain, y_train)

y_pred_rf = random_forest.predict(Xtest)

print("\nRANDOM FOREST")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))

#feature importance

dt_importance = pd.Series(
    decision_tree.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print(dt_importance)

plt.figure(figsize=(10, 6))

dt_importance.plot(kind="bar")

plt.title("Decision Tree Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")

plt.tight_layout()
plt.show()

plt.figure(figsize=(22, 12))

plot_tree(
    decision_tree,
    feature_names=X.columns,
    class_names=["Churn Yok", "Churn Var"],
    filled=True,
    rounded=True,
    fontsize=9
)

plt.title("Decision Tree")
plt.show()

scaler = StandardScaler()

X_train_scaled = Xtrain.copy()
X_test_scaled = Xtest.copy()

X_train_scaled[numeric_columns] = scaler.fit_transform(
    Xtrain[numeric_columns]
)

X_test_scaled[numeric_columns] = scaler.transform(
    Xtest[numeric_columns]
)

svm_model = SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    class_weight="balanced",
    random_state=42
)

svm_model.fit(
    X_train_scaled,
    y_train
)

y_pred_svm = svm_model.predict(
    X_test_scaled
)

print("SVM CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred_svm))

print("SVM CONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred_svm))

polynomial_logistic = Pipeline([
    (
        "polynomial",
        PolynomialFeatures(
            degree=2,
            include_bias=False
        )
    ),
    (
        "logistic",
        LogisticRegression(
            max_iter=3000,
            random_state=42
        )
    )
])

polynomial_logistic.fit(
    X_train_scaled,
    y_train
)

y_pred_logistic = polynomial_logistic.predict(
    X_test_scaled
)

print("POLYNOMIAL LOGISTIC REGRESSION CLASSIFICATION REPORT")
print(classification_report(y_test, y_pred_logistic))

print("POLYNOMIAL LOGISTIC REGRESSION CONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred_logistic))

'''
DECISION TREE

Classification Report:
              precision    recall  f1-score   support

           0       0.83      0.73      0.78        26
           1       0.46      0.60      0.52        10

    accuracy                           0.69        36
   macro avg       0.64      0.67      0.65        36
weighted avg       0.72      0.69      0.71        36


Confusion Matrix:
[[19  7]
 [ 4  6]]

RANDOM FOREST

Classification Report:
              precision    recall  f1-score   support

           0       0.72      0.88      0.79        26
           1       0.25      0.10      0.14        10

    accuracy                           0.67        36
   macro avg       0.48      0.49      0.47        36
weighted avg       0.59      0.67      0.61        36


Confusion Matrix:
[[23  3]
 [ 9  1]]
subscription_period      0.328221
income                   0.317670
age                      0.246298
support_request_count    0.107811
membership_type          0.000000
center_Antalya           0.000000
center_Diyarbakır        0.000000
center_Elazığ            0.000000
center_Malatya           0.000000
center_Tunceli           0.000000
dtype: float64
SVM CLASSIFICATION REPORT
              precision    recall  f1-score   support

           0       0.80      0.62      0.70        26
           1       0.38      0.60      0.46        10

    accuracy                           0.61        36
   macro avg       0.59      0.61      0.58        36
weighted avg       0.68      0.61      0.63        36

SVM CONFUSION MATRIX
[[16 10]
 [ 4  6]]
POLYNOMIAL LOGISTIC REGRESSION CLASSIFICATION REPORT
              precision    recall  f1-score   support

           0       0.72      0.81      0.76        26
           1       0.29      0.20      0.24        10

    accuracy                           0.64        36
   macro avg       0.50      0.50      0.50        36
weighted avg       0.60      0.64      0.62        36

POLYNOMIAL LOGISTIC REGRESSION CONFUSION MATRIX
[[21  5]
 [ 8  2]]
'''