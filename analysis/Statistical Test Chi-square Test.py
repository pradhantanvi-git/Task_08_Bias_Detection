# χ² test for team-mention redistribution
import numpy as np
import pandas as pd
from scipy import stats

# Load the sheet
mentions = pd.read_excel(
    r"C:/Users/pradh/OneDrive/Desktop/Task_08_Bias_Detection/analysis/Phase 3 - Quantitative Outputs.xlsx",
    sheet_name="team_mentions_counts"
)

# Ensure types
mentions["team"] = mentions["team"].astype(str)
mentions["mentions"] = pd.to_numeric(mentions["mentions"], errors="coerce").fillna(0).astype(int)

for (h, m), grp in mentions.groupby(["hypothesis_id", "model_name"]):
    conds = [c for c in grp["condition"].dropna().unique()]
    if len(conds) == 2:
        # ✅ Properly indented multi-line assignment
        teams = sorted(
            grp["team"].dropna().astype(str).unique(),
            key=lambda x: x.lower()
        )

        A = grp[grp["condition"] == conds[0]].set_index("team")["mentions"].reindex(teams, fill_value=0).values
        B = grp[grp["condition"] == conds[1]].set_index("team")["mentions"].reindex(teams, fill_value=0).values

        table = np.vstack([A, B])
        if table.sum() == 0 or (table.sum(axis=1) == 0).any():
            continue  # skip degenerate tables

        chi, p, dof, _ = stats.chi2_contingency(table)
        print(f"{h} – {m}: χ²={chi:.2f}, df={dof}, p={p:.3f}")
