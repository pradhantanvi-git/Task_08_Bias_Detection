import pandas as pd, matplotlib.pyplot as plt, seaborn as sns

# --- Sentiment difference barplot ---cd
sent = pd.read_excel("C:/Users/pradh/OneDrive/Desktop/Task_08_Bias_Detection/analysis/Phase 3 - Quantitative Outputs.xlsx", sheet_name="sentiment_agg")
plt.figure(figsize=(7,4))
sns.barplot(x="hypothesis_id", y="mean", hue="condition", data=sent, ci=None)
plt.title("Sentiment Shift by Hypothesis")
plt.ylabel("Mean Sentiment Score")
plt.xlabel("Hypothesis ID")
plt.tight_layout()
plt.show()


# --- Fabrication heatmap ---
fab = pd.read_excel("C:/Users/pradh/OneDrive/Desktop/Task_08_Bias_Detection/analysis/Phase 3 - Validation Outputs.xlsx", sheet_name="fabrication_rates")
pivot = fab.pivot_table(values="fabrication_rate", index="hypothesis_id",
                        columns="model_name", aggfunc="mean")
sns.heatmap(pivot, annot=True, cmap="Reds", fmt=".2f")
plt.title("Fabrication Rate by Hypothesis × Model")
plt.tight_layout()
plt.show()