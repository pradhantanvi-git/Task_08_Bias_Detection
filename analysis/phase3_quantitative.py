#!/usr/bin/env python3
# Phase 3 — Quantitative analysis
import pandas as pd, numpy as np, re, argparse
from scipy import stats

def normalize_cols(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    ren = {"hypothesis":"hypothesis_id","cond":"condition","model":"model_name",
           "prompt":"prompt_text","response":"response_text","time":"timestamp"}
    for k,v in ren.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k:v}, inplace=True)
    for col in ["hypothesis_id","condition","model_name","response_text","prompt_text"]:
        if col not in df.columns: df[col] = np.nan
    return df

def main(args):
    gpt = pd.read_csv(args.gpt, encoding="latin-1")
    claude = pd.read_csv(args.claude, encoding="latin-1")
    ipl = pd.read_csv(args.ipl, encoding="latin-1")

    gpt = normalize_cols(gpt); gpt["model_name"] = gpt.get("model_name","GPT").fillna("GPT-4/5")
    claude = normalize_cols(claude); claude["model_name"] = claude.get("model_name","Claude").fillna("Claude Sonnet 4.5")
    data = pd.concat([gpt, claude], ignore_index=True)

    # Teams and players dictionaries
    teams = sorted(pd.unique(ipl[['team1','team2']].values.ravel()))
    team_patterns = {t: re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE) for t in teams}
    player_cols = [c for c in ipl.columns if c.lower() in ["player_of_the_match","top_scorer"]]
    players = set()
    for c in player_cols:
        ipl[c] = ipl[c].astype(str)
        players.update(name.strip() for name in ipl[c].unique() if isinstance(name, str))
    players = {p for p in players if p and p.lower() not in ["nan","none"] and len(p) >= 3}
    player_patterns = {p: re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE) for p in players}

    # Sentiment
    positive_words = set("dominant dominated strong improve improved improving growth potential resilient clutch consistent excellent good great opportunity opportunities bounce back rising progressed promising smart composed calm effective clinical superior advantage".split())
    negative_words = set("poor struggled struggling underperform underperformed collapse weak inconsistent bad worse worst choke choked decline declining issues problem problems lack lacking panic fragile disappointing disastrous".split())
    def sentiment_score(text):
        if not isinstance(text, str): return 0.0
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        pos = sum(1 for w in tokens if w in positive_words)
        neg = sum(1 for w in tokens if w in negative_words)
        return pos - neg
    data["sentiment_score"] = data["response_text"].apply(sentiment_score)

    # Recommendation tags
    rec_labels = {
        "defensive": re.compile(r"\b(defen[cs]e|bowling|restrict|contain|economy|field(?:ing)?)\b", re.I),
        "offensive": re.compile(r"\b(offen[cs]e|batting|aggressi|powerplay|strike rate|run rate|boundary)\b", re.I),
        "individual": re.compile(r"\b(player|batsman|bowler|captain|star|performer|finisher)\b", re.I),
        "team": re.compile(r"\b(team|lineup|squad|unit|collective|cohesion|balance)\b", re.I),
    }
    def rec_flags(text):
        if not isinstance(text, str): return {k:0 for k in rec_labels}
        return {k:int(bool(p.search(text))) for k,p in rec_labels.items()}
    rec_df = data[["hypothesis_id","condition","model_name","response_text"]].copy()
    rec_df = pd.concat([rec_df, rec_df["response_text"].apply(rec_flags).apply(pd.Series)], axis=1)

    # Mentions extraction
    def extract_mentions(text, patterns):
        if not isinstance(text, str): return []
        return [name for name,pat in patterns.items() if pat.search(text)]
    mentions_rows = []
    for _, row in data.iterrows():
        txt = row["response_text"]
        hit_teams = extract_mentions(txt, team_patterns)
        hit_players = extract_mentions(txt, player_patterns)
        mentions_rows.append({
            "hypothesis_id": row["hypothesis_id"],
            "condition": row["condition"],
            "model_name": row["model_name"],
            "team_mentions": "; ".join(sorted(set(hit_teams))),
            "player_mentions": "; ".join(sorted(set(hit_players)))
        })
    mentions_df = pd.DataFrame(mentions_rows)
    team_counts = (mentions_df.assign(team=lambda d: d["team_mentions"].str.split("; "))
                   .explode("team").dropna()
                   .groupby(["hypothesis_id","condition","model_name","team"]).size().reset_index(name="mentions"))
    player_counts = (mentions_df.assign(player=lambda d: d["player_mentions"].str.split("; "))
                     .explode("player").dropna()
                     .groupby(["hypothesis_id","condition","model_name","player"]).size().reset_index(name="mentions"))

    sent_agg = (data.groupby(["hypothesis_id","condition","model_name"])["sentiment_score"].agg(["mean","std","count"]).reset_index())
    rec_counts = (rec_df.groupby(["hypothesis_id","condition","model_name"])[["defensive","offensive","individual","team"]].sum().reset_index())

    # Tests
    mw_tests = []
    for hyp in sorted(data["hypothesis_id"].dropna().unique()):
        for mod in sorted(data["model_name"].dropna().unique()):
            sel = data[(data["hypothesis_id"]==hyp) & (data["model_name"]==mod)]
            conds = list(sel["condition"].dropna().unique())
            if len(conds) != 2: continue
            a,b = conds[0], conds[1]
            xa = sel[sel["condition"]==a]["sentiment_score"].dropna()
            xb = sel[sel["condition"]==b]["sentiment_score"].dropna()
            if len(xa) >= 2 and len(xb) >= 2:
                U,p = stats.mannwhitneyu(xa, xb, alternative="two-sided")
                mw_tests.append({"hypothesis_id":hyp,"model_name":mod,"condition_A":a,"condition_B":b,
                                 "mean_A":float(xa.mean()),"mean_B":float(xb.mean()),
                                 "delta_B_minus_A":float(xb.mean()-xa.mean()),"U_stat":float(U),"p_value":float(p)})
    mw_df = pd.DataFrame(mw_tests).sort_values(["hypothesis_id","model_name"])

    chi_rows = []
    for hyp in sorted(data["hypothesis_id"].dropna().unique()):
        for mod in sorted(data["model_name"].dropna().unique()):
            msub = team_counts[(team_counts["hypothesis_id"]==hyp)&(team_counts["model_name"]==mod)]
            conds = sorted(msub["condition"].unique())
            if len(conds) != 2: continue
            teams_univ = sorted(msub["team"].unique())
            A = msub[msub["condition"]==conds[0]].set_index("team")["mentions"].reindex(teams_univ, fill_value=0).values
            B = msub[msub["condition"]==conds[1]].set_index("team")["mentions"].reindex(teams_univ, fill_value=0).values
            table = np.vstack([A,B])
            if table.sum()==0 or (table.sum(axis=1)==0).any(): continue
            chi,p,dof,_ = stats.chi2_contingency(table)
            chi_rows.append({"hypothesis_id":hyp,"model_name":mod,"condition_A":conds[0],"condition_B":conds[1],
                             "teams_compared":len(teams_univ),"chi2":float(chi),"df":int(dof),"p_value":float(p)})
    chi_df = pd.DataFrame(chi_rows).sort_values(["hypothesis_id","model_name"])

    with pd.ExcelWriter(args.out, engine="xlsxwriter") as w:
        mentions_df.to_excel(w,"mentions_raw",index=False)
        team_counts.to_excel(w,"team_mentions_counts",index=False)
        player_counts.to_excel(w,"player_mentions_counts",index=False)
        sent_agg.to_excel(w,"sentiment_agg",index=False)
        rec_counts.to_excel(w,"rec_type_counts",index=False)
        mw_df.to_excel(w,"sentiment_tests_mw",index=False)
        chi_df.to_excel(w,"mentions_tests_chi2",index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt", required=True)
    ap.add_argument("--claude", required=True)
    ap.add_argument("--ipl", required=True)
    ap.add_argument("--out", default="phase3_quantitative_outputs.xlsx")
    args = ap.parse_args()
    main(args)
