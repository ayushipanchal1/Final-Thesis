import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from lightgbm import LGBMClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
import warnings
warnings.filterwarnings("ignore")

################# Loading data & preprocessing it #################
data = pd.read_csv("NEW DATASET\\Mobile Reviews Sentiment.csv")
data = data[data["verified_purchase"] == True]
data = data.drop_duplicates()

textColumns = ["brand", "model", "sentiment", "country", "source"]
for i in textColumns:
    data[i] = data[i].astype(str).str.lower().str.strip()

################# Encoding sentiment #################
sentiment_map = {
    "negative": -1,
    "neutral":0,
    "positive":1
}
data["encodedSentiment"] = data["sentiment"].map(sentiment_map)

################# Target Variable #################
acceptance_map = {
    1: "very low",
    2: "low",
    3: "medium",
    4: "high",
    5: "very high"
}
data["acceptance_class"] = data["rating"].map(acceptance_map)

################# Selecting Features #################
#here model is added just to displaying similar products
X = data[[
    "brand",
    "model",     
    "price_usd",
    "battery_life_rating",
    "camera_rating",
    "display_rating",
    "design_rating",
    "performance_rating",
    "encodedSentiment"
]]
y = data["rating"]

################# Splitting dataset into train and test #################
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.20, random_state=42,stratify=y)

################# Preprocessing Pipeline #################
catFeatures = ["brand"]
numFeatures = [
    "price_usd",
    "battery_life_rating",
    "camera_rating",
    "display_rating",
    "design_rating",
    "performance_rating",
    "encodedSentiment"
    ]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numFeatures),
        ("cat", OneHotEncoder(handle_unknown="ignore"), catFeatures)
    ])

# ################# MODEL 1: Baseline Logistic Regression #################
lr_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        solver="lbfgs"
    ))
])

lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

print("-" * 35)
print("Baseline logistic regression")
print("-" * 35)
print("Accuracy :", accuracy_score(y_test, y_pred_lr))
print("Macro F1 :", f1_score(y_test, y_pred_lr,average="macro"))
print("\nClassification report:")
print(classification_report(y_test, y_pred_lr))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_lr))

# ################# MODEL 2: Tuned Logistic #################
lr_parameters = {
    "classifier__C": [0.01, 0.1, 1, 10, 100],
    "classifier__class_weight": [None, "balanced"]
}

lr_grid = GridSearchCV(
    estimator=lr_model,
    param_grid=lr_parameters,
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
    verbose=1
)

lr_grid.fit(X_train, y_train)

print("\nBest LR parameters:", lr_grid.best_params_)
print("Best LR macro F1:", lr_grid.best_score_)

best_lr_model = lr_grid.best_estimator_
y_pred_lr_tuned = best_lr_model.predict(X_test)

print("\n"+"-" * 35)
print("Tuned logistic regression")
print("-" * 35)
print("Tuned accuracy:", accuracy_score(y_test, y_pred_lr_tuned))
print("Tuned macro F1:", f1_score(y_test, y_pred_lr_tuned, average="macro"))
print("\nClassification report:")
print(classification_report(y_test, y_pred_lr_tuned))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_lr_tuned))

# ################# MODEL 3: Baseline Random Forest #################
rf_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))])

rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("-" * 35)
print("Baseline random forest")
print("-" * 35)
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Macro F1:", f1_score(y_test, y_pred_rf, average="macro"))
print("\nClassification report:")
print(classification_report(y_test, y_pred_rf))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_rf))

# ################# MODEL 4: Tuned Random Forest #################
rf_param_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__max_depth": [None, 10, 20, 30],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4]
}

rf_grid = GridSearchCV(
    estimator=rf_model,
    param_grid=rf_param_grid,
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
    verbose=1
)

rf_grid.fit(X_train, y_train)

print("\nBest RF parameters:", rf_grid.best_params_)
print("Best RF macro F1:", rf_grid.best_score_)

best_rf_model = rf_grid.best_estimator_
y_pred_rf_tuned = best_rf_model.predict(X_test)

print("\n" + "-"* 35)
print("Tuned random forest")
print("-" * 35)
print("Tuned accuracy:", accuracy_score(y_test, y_pred_rf_tuned))
print("Tuned macro F1:", f1_score(y_test, y_pred_rf_tuned, average="macro"))
print("\nClassification report:")
print(classification_report(y_test, y_pred_rf_tuned))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_rf_tuned))

################## MODEL 5: Baseline LightGBM #################
lgbm_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LGBMClassifier(
        objective="multiclass",
        random_state=42,
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        verbose=-1
    ))
])

lgbm_model.fit(X_train, y_train)
y_pred_lgbm = lgbm_model.predict(X_test)

print("-" * 35)
print("Baseline LightGBM")
print("-" * 35)
print("Accuracy:", accuracy_score(y_test, y_pred_lgbm))
print("Macro F1:", f1_score(y_test, y_pred_lgbm, average="macro"))
print("\nClassification report:")
print(classification_report(y_test, y_pred_lgbm))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_lgbm))

################## MODEL 6: Tuned LightGBM #################
lgbm_param_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__learning_rate": [0.05, 0.1],
    "classifier__num_leaves": [30, 50],
    "classifier__max_depth": [10, 20],
    "classifier__min_child_samples": [20, 30]
}

lgbm_grid = GridSearchCV(
    estimator=lgbm_model,
    param_grid=lgbm_param_grid,
    scoring="f1_macro",
    cv=5,
    n_jobs=-1,
    verbose=1
)

lgbm_grid.fit(X_train, y_train)

print("\nBest LightGBM parameters:", lgbm_grid.best_params_)
print("Best LightGBM macro F1:", lgbm_grid.best_score_)

best_lgbm_model = lgbm_grid.best_estimator_
y_pred_lgbm_tuned = best_lgbm_model.predict(X_test)

print("\n" + "-" *35)
print("Tuned LightGBM")
print("-" * 35)
print("Tuned accuracy:", accuracy_score(y_test, y_pred_lgbm_tuned))
print("Tuned macro F1:", f1_score(y_test, y_pred_lgbm_tuned, average="macro"))
print("\nClassification report:")
print(classification_report(y_test, y_pred_lgbm_tuned))
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_lgbm_tuned))

################## MODEL 7: Baseline Decision Tree #################
dt_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

print("-" * 35)
print("Baseline Decision Tree")
print("-" * 35)
print("Accuracy :", accuracy_score(y_test, y_pred_dt))
print("Macro F1 :", f1_score(y_test, y_pred_dt, average="macro"))
print(classification_report(y_test, y_pred_dt))

################## MODEL 8: Tuned Decision Tree #################
dt_param_grid = {
    "classifier__max_depth":[3, 5, 10, 20, None],
    "classifier__min_samples_split":[2, 5, 10],
    "classifier__min_samples_leaf":[1, 2, 4],
    "classifier__criterion":["gini", "entropy"]
}

dt_grid = GridSearchCV(
    estimator= dt_model,
    param_grid = dt_param_grid,
    scoring = "f1_macro",
    cv = 5,
    n_jobs= -1,
    verbose= 1
)
dt_grid.fit(X_train, y_train)

print("\nBest DT parameters:", dt_grid.best_params_)
best_dt_model= dt_grid.best_estimator_
y_pred_dt_tuned = best_dt_model.predict(X_test)

print("-" * 35)
print("Tuned Decision Tree")
print("-" * 35)
print("Tuned accuracy :", accuracy_score(y_test, y_pred_dt_tuned))
print("Tuned macro F1 :", f1_score(y_test, y_pred_dt_tuned, average="macro"))
print(classification_report(y_test, y_pred_dt_tuned))

################## MODEL 9: Baseline SVM #################
svm_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", SVC(
        kernel="rbf",
        random_state=42,
        probability=True
    ))
])
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

print("-" * 35)
print("Baseline SVM")
print("-" * 35)
print("Accuracy :", accuracy_score(y_test, y_pred_svm))
print("Macro F1 :", f1_score(y_test, y_pred_svm, average="macro"))
print(classification_report(y_test, y_pred_svm))

################## MODEL 10: Tuned SVM #################
svm_param_grid = [
    {
        "classifier__C": [0.1, 1, 10],
        "classifier__kernel":["linear"]
    },
    {
        "classifier__C":[0.1, 1, 10],
        "classifier__kernel":["rbf"],
        "classifier__gamma":["scale", "auto"]
    }
]

svm_grid = GridSearchCV(
    estimator= svm_model,
    param_grid = svm_param_grid,
    scoring = "f1_macro",
    cv = 5,
    n_jobs= -1,
    verbose = 1
)
svm_grid.fit(X_train, y_train)

print("\nBest SVM parameters:", svm_grid.best_params_)
best_svm_model = svm_grid.best_estimator_
y_pred_svm_tuned = best_svm_model.predict(X_test)

print("-" * 35)
print("Tuned SVM")
print("-" * 35)
print("Tuned accuracy :", accuracy_score(y_test, y_pred_svm_tuned))
print("Tuned macro F1 :", f1_score(y_test, y_pred_svm_tuned, average="macro"))
print(classification_report(y_test, y_pred_svm_tuned))

################## MODEL 11: Baseline KNN #################
knn_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)

print("-" * 35)
print("Baseline KNN")
print("-" * 35)
print("Accuracy :", accuracy_score(y_test, y_pred_knn))
print("Macro F1 :", f1_score(y_test, y_pred_knn, average="macro"))
print(classification_report(y_test, y_pred_knn))

################## MODEL 12: Tuned KNN #################
knn_clf_param_grid = {
    "classifier__n_neighbors":[3,5,7,9,11],
    "classifier__weights": ["uniform", "distance"],
    "classifier__metric": ["euclidean", "manhattan"]
}

knn_grid = GridSearchCV(
    estimator = knn_model,
    param_grid = knn_clf_param_grid,
    scoring = "f1_macro",
    cv= 5,
    n_jobs = -1,
    verbose = 1
)
knn_grid.fit(X_train, y_train)

print("\nBest KNN parameters:", knn_grid.best_params_)
best_knn_model= knn_grid.best_estimator_
y_pred_knn_tuned = best_knn_model.predict(X_test)

print("-" * 35)
print("Tuned KNN Classifier")
print("-" * 35)
print("Tuned accuracy :", accuracy_score(y_test, y_pred_knn_tuned))
print("Tuned macro F1 :", f1_score(y_test, y_pred_knn_tuned, average="macro"))
print(classification_report(y_test, y_pred_knn_tuned))

#XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX

# ################# Similarity #################
simFeatures = [
    "price_usd",
    "battery_life_rating",
    "camera_rating",
    "display_rating",
    "design_rating",
    "performance_rating",
    "encodedSentiment"
]

similarity_preprocessor = ColumnTransformer(
    transformers=[("num", StandardScaler(), simFeatures)])

X_train_transformed = similarity_preprocessor.fit_transform(X_train[simFeatures])

knn = NearestNeighbors(n_neighbors=6,metric="euclidean")
knn.fit(X_train_transformed)

# ################# Saving the models #################
joblib.dump(lr_model,"lr_model.pkl")
joblib.dump(best_lr_model,"best_lr_model.pkl")

joblib.dump(rf_model,"rf_model.pkl")
joblib.dump(best_rf_model,"best_rf_model.pkl")

joblib.dump(lgbm_model,"lgbm_model.pkl")
joblib.dump(best_lgbm_model,"best_lgbm_model.pkl")

joblib.dump(dt_model, "dt_model.pkl")
joblib.dump(best_dt_model, "best_dt_model.pkl")

joblib.dump(svm_model,"svm_model.pkl")
joblib.dump(best_svm_model,"best_svm_model.pkl")

joblib.dump(knn_model,"knn_model.pkl")
joblib.dump(best_knn_model,"best_knn_model.pkl")


joblib.dump(knn,"knn_similarity.pkl")
joblib.dump(similarity_preprocessor,"similarity_preprocessor.pkl")

joblib.dump(simFeatures, "similarity_features.pkl")

X_train.to_csv("X_train.csv", index=False)
y_train.to_csv("y_train.csv",index=False)

X_test.to_csv("X_test.csv",index=False)
y_test.to_csv("y_test.csv",index=False)

joblib.dump(sentiment_map,"sentiment_map.pkl")
joblib.dump(acceptance_map,"acceptance_map.pkl")
