import numpy as np
import pandas as pd
import joblib
import shap
from textblob import TextBlob
from scipy.stats import mode
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

################# Loading models #################
baseline_logistic_model = joblib.load("lr_model.pkl")
knn = joblib.load("knn_similarity.pkl")
similarity_preprocessor = joblib.load("similarity_preprocessor.pkl")
sentiment_map= joblib.load("sentiment_map.pkl")
acceptance_map= joblib.load("acceptance_map.pkl")
simFeatures = joblib.load("similarity_features.pkl")
background_data = joblib.load("background_data.pkl") #loading background data for SHAP 

# Loading training data for similarity retrieval
# X_train now contains model column for display
X_train = pd.read_csv("X_train.csv")
y_train = pd.read_csv("y_train.csv")["rating"]

numFeatures = [
    "price_usd",
    "battery_life_rating",
    "camera_rating",
    "display_rating",
    "design_rating",
    "performance_rating",
    "encodedSentiment"
]

featureDisplayNames = {
    "price_usd": "Price",
    "battery_life_rating": "Battery Life Rating",
    "camera_rating":"Camera Rating",
    "display_rating": "Display Rating",
    "design_rating":"Design Rating",
    "performance_rating":"Performance Rating",
    "encodedSentiment":"Sentiment"
}

################# Calculating confidence score #################
def confidence(neighbor_ratings, classifier_proba):
    majority_rating= mode(neighbor_ratings,keepdims=True).mode[0]
    neighbor_agreement = np.sum(neighbor_ratings==majority_rating)/len(neighbor_ratings)
    classifier_conf= np.max(classifier_proba)
    final_confidence= (neighbor_agreement+classifier_conf)/2*100
    return (round(final_confidence,2),round(neighbor_agreement*100,2),round(classifier_conf*100,2))

def plotShap(output, predicted_class):
    output_sorted = output.sort_values("shap_value", ascending=True)
    shap_vals = output_sorted["shap_value"].values
    norm = plt.Normalize(vmin=shap_vals.min(), vmax=shap_vals.max())
    colors = plt.cm.plasma(norm(shap_vals))
    fig, ax = plt.subplots(figsize=(8, 5)) 
    ax.barh(output_sorted["feature"],shap_vals,color=colors)
    ax.set_xlabel("SHAP Value")
    ax.set_ylabel("Feature")
    ax.set_title(f"SHAP Explanation for Predicted Class: {predicted_class.upper()}", fontdict={"fontweight":"bold"})
    ax.grid(axis='x', linestyle='-', alpha=0.4)
    sm = plt.cm.ScalarMappable(cmap="plasma", norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax)
    plt.tight_layout()
    plt.show()

def explain(user_input, predicted_class):
    classes = baseline_logistic_model.named_steps["classifier"].classes_
    class_names = [acceptance_map[c] for c in classes]
    pred_idx = class_names.index(predicted_class)
    preprocessor= baseline_logistic_model.named_steps["preprocessor"]
    transformed_input = preprocessor.transform(user_input)
    explainer = shap.LinearExplainer(baseline_logistic_model.named_steps["classifier"],background_data)
    shap_values = explainer.shap_values(transformed_input)
    shap_for_class = shap_values[0,:,pred_idx]
    num_shap_values = shap_for_class[:len(numFeatures)]
    brand_shap = round(float(np.sum(shap_for_class[len(numFeatures):])), 4)
    output = pd.DataFrame({
        "feature": [featureDisplayNames[f] for f in numFeatures],
        "shap_value": np.round(num_shap_values,4)
    })
    brand = pd.DataFrame({
        "feature":["Brand"],
        "shap_value":[brand_shap]
    })
    output = pd.concat([output,brand],ignore_index=True).sort_values("shap_value",ascending=False).reset_index(drop=True)
    print("\n"+"-"*35)
    print(f"Features influencing the prediction for class: {predicted_class}")
    print("-" *35)
    for _, row in output.iterrows():
        print(f"{row['feature']}: {row['shap_value']}")    
    plotShap(output, predicted_class)

################# Prediction function #################
def predict():
    print("\n"+"-"*35)
    print("New product details:")
    print("-"*35)
    brand = input("Enter Brand Name: ").lower().strip()
    while True:
        price_usd = float(input("Enter Price in USD: "))
        if price_usd > 0:
            break
        else:
            print("Invalid input.")       
    while True:
        battery_life_rating = float(input("Enter Battery Life Rating (1-5): "))
        if 1 <= battery_life_rating <= 5:
            break
        else:
            print("Invalid input.")
    while True:
        camera_rating = float(input("Enter Camera Rating (1-5): "))
        if 1 <= camera_rating <= 5:
            break
        else:
            print("Invalid input.")
    while True:
        display_rating = float(input("Enter Display Rating (1-5): "))
        if 1 <= display_rating <= 5:
            break
        else:
            print("Invalid input.")
    while True:
        design_rating = float(input("Enter Design Rating (1-5): "))
        if 1 <= design_rating <= 5:
            break
        else:
            print("Invalid input.")
    while True:
        performance_rating = float(input("Enter Performance Rating (1-5): "))
        if 1 <= performance_rating <= 5:
            break
        else:
            print("Invalid input.")

    review = input("Review: ").strip()

    blob= TextBlob(review)
    score= blob.sentiment.polarity

    if score > 0.1:
        sentiment= "positive"
        encoded_sentiment = 1
    elif score < -0.1:
        sentiment = "negative"
        encoded_sentiment = -1
    else:
        sentiment= "neutral"
        encoded_sentiment = 0

    user_input = pd.DataFrame([{
        "brand":brand,
        "model":"new", # keeping this just to display
        "price_usd":price_usd,
        "battery_life_rating": battery_life_rating,
        "camera_rating":camera_rating,
        "display_rating":display_rating,
        "design_rating":design_rating,
        "performance_rating": performance_rating,
        "encodedSentiment": encoded_sentiment
    }])

    sim_input = user_input[simFeatures]
    transformed_data = similarity_preprocessor.transform(sim_input)

    # Nearest neighbours
    dist,idxs= knn.kneighbors(transformed_data,n_neighbors=15)
    neighbor_ratings= y_train.iloc[idxs[0]].values
    neighbor_classes = [acceptance_map[r] for r in neighbor_ratings]

    # Similar products table
    similar_products= X_train.iloc[idxs[0]].copy()
    similar_products["rating"]= neighbor_ratings
    similar_products["acceptance_class"] = neighbor_classes
    similar_products["distance"]= np.round(dist[0], 4)
    similar_products= similar_products.reset_index(drop=True)

    similar_products = similar_products.drop_duplicates(subset=["model"], keep="first").head(6).reset_index(drop=True)

    # Majority vote from neighbors after removing duplicates
    top6 = similar_products["rating"].values
    majority_rating = mode(top6,keepdims=True).mode[0]
    similarity_prediction = acceptance_map[majority_rating]

    # Logistic regression prediction
    classifier_rating = baseline_logistic_model.predict(user_input)[0]
    classifier_prediction = acceptance_map[classifier_rating]
    classifier_proba= baseline_logistic_model.predict_proba(user_input)[0]

    # Confidence score
    final_confidence,neighbor_conf,classifier_conf = confidence(top6, classifier_proba)

    # Final prediction is similarity based
    final_prediction = classifier_prediction  
    similar_products.index = similar_products.index+1

    print("\n"+ "-"*35) 
    print("Top 6 similar products")
    print("-" *35)
    print(similar_products[["brand","model","price_usd","battery_life_rating","camera_rating","display_rating","design_rating","performance_rating","rating","acceptance_class","distance"]].to_string())
    print("\n"+"-"*35)
    print("Predictions and Confidence")
    print("-"*35)
    print(f"Similarity Reference : {similarity_prediction.upper()}")
    print(f"Final Prediction: {final_prediction.upper()}")
    print(f"Neighbor Agreement: {neighbor_conf}%")
    print(f"Classifier Confidence: {classifier_conf}%")
    print(f"Overall Confidence: {final_confidence}%")
    print("-" * 35)
    explain(user_input,classifier_prediction)
    return final_prediction,final_confidence,similar_products

predict()
