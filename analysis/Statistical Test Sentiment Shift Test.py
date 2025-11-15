import pandas as pd, numpy as np
from scipy import stats
# Example: sentiment shift test (already inside analyze_bias.py)
df = pd.read_excel("C:/Users/pradh/OneDrive/Desktop/Task_08_Bias_Detection/analysis/Phase 3 - Quantitative Outputs.xlsx", sheet_name="sentiment_agg")

for (h, m), sub in df.groupby(["hypothesis_id","model_name"]):
    conds = sub["condition"].unique()
    if len(conds) == 2:
        A = sub.loc[sub["condition"]==conds[0],"mean"].dropna()
        B = sub.loc[sub["condition"]==conds[1],"mean"].dropna()
        if len(A)>0 and len(B)>0:
            U,p = stats.mannwhitneyu(A,B,alternative="two-sided")
            print(f"{h}-{m}: p={p:.3f}, significant={p<0.05}")
