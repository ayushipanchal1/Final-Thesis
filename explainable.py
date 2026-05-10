import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

baseline_logistic_model = joblib.load("lr_model.pkl")
X_train= pd.read_csv("X_train.csv")

################# Define features #################
numFeatures = [
    "price_usd",
    "battery_life_rating",
    "camera_rating",
    "display_rating",
    "design_rating",
    "performance_rating",
    "encodedSentiment"
]

# same preprocessor used during training
preprocessor = baseline_logistic_model.named_steps["preprocessor"]

# transforming all training data to create background dataset for SHAP
background_data = preprocessor.transform(X_train[["brand"]+numFeatures])

################# Saving background data #################
joblib.dump(background_data,"background_data.pkl")
