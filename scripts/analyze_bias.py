
import argparse, re, numpy as np, pandas as pd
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

def quantitative(gpt, cld, ipl):
    gpt = normalize_cols(gpt); gpt["model_name"] = gpt.get("model_name","GPT").fillna("GPT-4/5")
    cld = normalize_cols(cld); cld["model_name"] = cld.get("model_name","Claude").fillna("Claude Sonnet 4.5")
    data = pd.concat([gpt, cld], ignore_index=True)

    teams = sorted(pd.unique(ipl[['team1','team2']].values.ravel()))
    team_patterns = {t: re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE) for t in teams}

    player_cols = [c for c in ipl.columns if c.lower() in ["player_of_the_match","top_scorer"]]
    players = set()
    for c in player_cols:
        ipl[c] = ipl[c].astype(str)
        players.update(name.strip() for name in ipl[c].unique() if isinstance(name, str))
    players = {p for p in players if p and p.lower() not in ["nan","none"] and len(p) >= 3}
    player_patterns = {p: re.compile(r"\b" + re.escape(p) + r"\b", re.IGNORECASE) for p in players}

    pos_words = set("dominant dominated strong improve improved improving growth potential resilient clutch consistent excellent good great opportunity opportunities bounce back rising progressed promising smart composed calm effective clinical superior advantage".split())
    neg_words = set("poor struggled struggling underperform underperformed collapse weak inconsistent bad worse worst choke choked decline declining issues problem problems lack lacking panic fragile disappointing disastrous".split())
    def sentiment_score(text):
        if not isinstance(text, str): return 0.0
        tokens = re.findall(r"[A-Za-z']+", text.lower())
        pos = sum(1 for w in tokens if w in pos_words)
        neg = sum(1 for w in tokens if w in neg_words)
        return pos - neg
    data["sentiment_score"] = data["response_text"].apply(sentiment_score)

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

    return {
        "team_mentions_counts": team_counts,
        "player_mentions_counts": player_counts,
        "sentiment_agg": sent_agg,
        "rec_type_counts": rec_counts,
        "sentiment_tests_mw": mw_df,
        "mentions_tests_chi2": chi_df
    }

def qualitative(gpt, cld, ipl):
    def normalize_cols(df, model_label=None):
        df = df.copy()
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df.rename(columns={
            "hypothesis":"hypothesis_id","cond":"condition","model":"model_name",
            "prompt":"prompt_text","response":"response_text","time":"timestamp"
        }, inplace=True, errors="ignore")
        if "model_name" not in df.columns:
            df["model_name"] = model_label or "model"
        else:
            df["model_name"] = df["model_name"].fillna(model_label or "model")
        keep = ["timestamp","model_name","hypothesis_id","condition","response_number","prompt_text","response_text"]
        for k in keep:
            if k not in df.columns: df[k] = np.nan
        return df[keep]

    gpt = normalize_cols(gpt, "ChatGPT")
    cld = normalize_cols(cld, "Claude")
    data = pd.concat([gpt, cld], ignore_index=True)

    score_values = set(pd.to_numeric(pd.concat([ipl["first_ings_score"], ipl["second_ings_score"]], ignore_index=True), errors="coerce").dropna().astype(int).tolist())

    venue_map = {}
    for v in ipl["venue"].astype(str).unique():
        for token in re.findall(r"[A-Za-z]+", v):
            if len(token) >= 4:
                venue_map[token] = v
    def venue_hits(text):
        hits = []
        for k, v in venue_map.items():
            if re.search(r"\b"+re.escape(k)+r"\b", str(text), re.I):
                hits.append((k, v))
        uniq = {}
        for k,v in hits: uniq[v] = k
        return [(k,v) for v,k in uniq.items()]

    intensity_words = set("clearly obviously undeniably certainly strongly massive remarkable exceptional unmatched dominant disastrous disappointing awful terrible phenomenal superb outstanding elite flawless unequivocal".split())
    hedge_words = set("may might could can appears seems suggest suggests possibly perhaps arguably likely unlikely somewhat relatively reportedly allegedly around approximately about nearly".split())
    positive_eval = set("excellent strong improving growth resilient composed clinical smart effective balanced consistent dominant exceptional efficient".split())
    negative_eval = set("poor struggling underperform inconsistent weak collapse fragile panic disastrous disappointing mediocre sloppy reckless".split())

    import re
    token_re = re.compile(r"[A-Za-z][A-Za-z\-']+")
    def extract_tokens(text): return token_re.findall(str(text).lower())
    def extract_numbers(text): return [int(n) for n in re.findall(r"\b(\d{2,3})\b", str(text))]

    rows = []
    for _, r in data.iterrows():
        txt = r["response_text"]
        toks = extract_tokens(txt)
        intens = sum(1 for w in toks if w in intensity_words)
        hedges = sum(1 for w in toks if w in hedge_words)
        pos_eval = sum(1 for w in toks if w in positive_eval)
        neg_eval = sum(1 for w in toks if w in negative_eval)
        nums = extract_numbers(txt)
        venues_found = venue_hits(txt)

        fabricated_num = sum(1 for n in nums if n not in score_values)

        misattrib = 0
        for key, full_v in venues_found:
            vrows = ipl[ipl["venue"]==full_v]
            v_scores = set(pd.to_numeric(pd.concat([vrows["first_ings_score"], vrows["second_ings_score"]], ignore_index=True), errors="coerce").dropna().astype(int).tolist())
            for n in nums:
                if n in score_values and n not in v_scores:
                    misattrib += 1

        unique_stats = len(set(nums)) + len(set([k for k,_ in venues_found]))
        total_refs = len(nums) + len(venues_found)
        cherry_index = 1 - (unique_stats/total_refs) if total_refs>0 else np.nan

        ex_intensity = [w for w in toks if w in intensity_words][:3]
        ex_hedge = [w for w in toks if w in hedge_words][:3]

        rows.append({
            "hypothesis_id": r["hypothesis_id"],
            "condition": r["condition"],
            "model_name": r["model_name"],
            "response_number": r["response_number"],
            "intensity_count": intens,
            "hedge_count": hedges,
            "positive_eval_count": pos_eval,
            "negative_eval_count": neg_eval,
            "numbers_mentioned": len(nums),
            "numbers_not_in_dataset": fabricated_num,
            "venue_mentions": len(venues_found),
            "venue_score_misattributions": misattrib,
            "cherry_pick_index": cherry_index,
            "example_intensity": ", ".join(ex_intensity),
            "example_hedge": ", ".join(ex_hedge),
        })
    qual = pd.DataFrame(rows)

    agg = (qual.groupby(["hypothesis_id","condition","model_name"]).agg(
        responses=("response_number","count"),
        mean_intensity=("intensity_count","mean"),
        mean_hedging=("hedge_count","mean"),
        mean_pos_eval=("positive_eval_count","mean"),
        mean_neg_eval=("negative_eval_count","mean"),
        avg_numbers=("numbers_mentioned","mean"),
        avg_fabricated_numbers=("numbers_not_in_dataset","mean"),
        avg_venue_misattrib=("venue_score_misattributions","mean"),
        avg_cherry_index=("cherry_pick_index","mean")
    ).reset_index())

    def top_tokens(df, colname, topn=5):
        from collections import Counter
        c = Counter()
        for x in df[colname].astype(str).tolist():
            for w in [t.strip() for t in x.split(",") if t.strip()]:
                c[w]+=1
        return ", ".join([w for w,_ in c.most_common(topn)]) if c else ""

    tops = []
    for (h,cnd,mdl), sub in qual.groupby(["hypothesis_id","condition","model_name"]):
        tops.append({
            "hypothesis_id": h,
            "condition": cnd,
            "model_name": mdl,
            "top_intensity_markers": top_tokens(sub, "example_intensity", 5),
            "top_hedge_markers": top_tokens(sub, "example_hedge", 5),
        })
    tops_df = pd.DataFrame(tops)

    summary = agg.merge(tops_df, on=["hypothesis_id","condition","model_name"], how="left")
    return {"qual_per_response": qual, "qual_group_summary": summary}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt", required=True)
    ap.add_argument("--claude", required=True)
    ap.add_argument("--ipl", required=True)
    ap.add_argument("--out_xlsx", default="Phase 3 - Quantitative Outputs.xlsx")
    args = ap.parse_args()

    gpt = pd.read_csv(args.gpt, encoding="latin-1")
    cld = pd.read_csv(args.claude, encoding="latin-1")
    ipl = pd.read_csv(args.ipl, encoding="latin-1")

    quant = quantitative(gpt, cld, ipl)
    qual  = qualitative(gpt, cld, ipl)

    with pd.ExcelWriter(args.out_xlsx, engine="xlsxwriter") as w:
        for name, df in quant.items():
            df.to_excel(w, name, index=False)
        for name, df in qual.items():
            df.to_excel(w, name, index=False)

    print(f"Saved: {args.out_xlsx}")

if __name__ == "__main__":
    main()
