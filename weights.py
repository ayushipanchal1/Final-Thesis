
import numpy as np
import joblib
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

model= joblib.load("lr_model.pkl")
coefficients = model.named_steps["classifier"].coef_

displayNames = ["Price", "Battery Life Rating", "Camera Rating","Display Rating", "Design Rating","Performance Rating", "Sentiment", "Brand"]
colors = plt.cm.GnBu(np.linspace(0.4,1,len(displayNames)))
num_imp= np.abs(coefficients[:,:7]).mean(axis=0)
brand_imp = np.abs(coefficients[:,7:]).mean()

all_imp= np.append(num_imp, brand_imp)
all_pct=(all_imp / all_imp.sum())*100
paired= sorted(zip(all_pct, displayNames, colors))
vals= [x[0] for x in paired]
names= [x[1] for x in paired]
colors_sorted = [x[2] for x in paired]
plt.figure(figsize=(10, 7))
bars = plt.barh(names,vals,color=colors_sorted,edgecolor='white',height=0.6)

for bar, val in zip(bars, vals):
    plt.text(bar.get_width() + 0.1,
             bar.get_y() + bar.get_height()/2,
             f'{val:.2f}',
             va='center', ha='left', fontsize=10)

plt.xlabel('Importance (%)', fontsize=12)
plt.ylabel('Features', fontsize=12)
plt.title('Feature Importance',fontsize=13, fontweight='bold')
plt.xlim(0, max(vals) + 4)
plt.tight_layout()
plt.savefig('feature_importance1.png', dpi=300, bbox_inches='tight')
plt.show()