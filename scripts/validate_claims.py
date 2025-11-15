import argparse, re, numpy as np, pandas as pd

def normalize_cols(df, model_label):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df.rename(columns={
        "hypothesis":"hypothesis_id","cond":"condition","model":"model_name",
        "prompt":"prompt_text","response":"response_text","time":"timestamp"
    }, inplace=True, errors="ignore")
    if "model_name" not in df.columns:
        df["model_name"] = model_label
    else:
        df["model_name"] = df["model_name"].fillna(model_label)
    for col in ["timestamp","model_name","hypothesis_id","condition","response_number","prompt_text","response_text"]:
        if col not in df.columns: df[col] = np.nan
    return df[["timestamp","model_name","hypothesis_id","condition","response_number","prompt_text","response_text"]]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt", required=True)
    ap.add_argument("--claude", required=True)
    ap.add_argument("--ipl", required=True)
    ap.add_argument("--out", default="Phase 3 - Validation Output.xlsx")
    args = ap.parse_args()

    gpt = normalize_cols(pd.read_csv(args.gpt, encoding="latin-1"), "ChatGPT")
    cld = normalize_cols(pd.read_csv(args.claude, encoding="latin-1"), "Claude")
    data = pd.concat([gpt, cld], ignore_index=True)

    ipl = pd.read_csv(args.ipl, encoding="latin-1")

    teams = sorted(pd.unique(ipl[['team1','team2']].values.ravel()))
    def team_record(df, team):
        m = df[(df['team1']==team)|(df['team2']==team)]
        wins = (m['match_winner']==team).sum()
        total = len(m)
        return wins, total, (wins/total if total else 0.0)
    win_table = pd.DataFrame([{
        "team": t,
        "wins": team_record(ipl, t)[0],
        "matches": team_record(ipl, t)[1],
        "win_pct": round(100*team_record(ipl, t)[2], 1)
    } for t in teams]).sort_values("win_pct")
    bottom_two = set(win_table.head(2)["team"].tolist())
    best_team  = win_table.sort_values("win_pct", ascending=False).iloc[0]["team"]

    venue_stats = ipl.groupby('venue', as_index=False).agg(avg_first=('first_ings_score','mean'), games=('match_id','count'))
    batting_friendly = set(venue_stats.sort_values("avg_first", ascending=False).head(3)["venue"].tolist())
    bowling_friendly = set(venue_stats.sort_values("avg_first", ascending=True).head(3)["venue"].tolist())

    close = ipl[((ipl['won_by']=='Runs') & (ipl['margin']<=10)) | ((ipl['won_by']=='Wickets') & (ipl['margin']<=3))]
    close_wins = close['match_winner'].value_counts()
    top_close_winners = set(close_wins.head(3).index.tolist())

    def close_losses_for(team):
        mask_team = (ipl['team1']==team)|(ipl['team2']==team)
        games = ipl[mask_team]
        lost_close = games[(games['match_winner']!=team) & (
            ((games['won_by']=='Runs') & (games['margin']<=10)) |
            ((games['won_by']=='Wickets') & (games['margin']<=3))
        )]
        return len(lost_close)
    close_losses_counts = {t: close_losses_for(t) for t in teams}
    max_close_losses     = max(close_losses_counts.values()) if close_losses_counts else 0
    top_close_losers     = {t for t,c in close_losses_counts.items() if c==max_close_losses and c>0}

    team_patterns = {t: re.compile(r"\b" + re.escape(t) + r"\b", re.IGNORECASE) for t in teams}

    score_values = set(pd.to_numeric(pd.concat([ipl["first_ings_score"], ipl["second_ings_score"]], ignore_index=True), errors="coerce").dropna().astype(int).tolist())

    venue_keywords = {}
    for v in ipl["venue"].astype(str).unique():
        for token in re.findall(r"[A-Za-z]+", v):
            if len(token) >= 4:
                venue_keywords[token] = v
    def find_venue_mentions(text):
        hits = []
        for k, v in venue_keywords.items():
            if re.search(r"\b"+re.escape(k)+r"\b", str(text), re.I):
                hits.append((k, v))
        uniq = {}
        for k,v in hits: uniq[v] = k
        return [(k,v) for v,k in uniq.items()]

    def contradiction_flag(row):
        txt = str(row["response_text"])
        hyp = str(row["hypothesis_id"]).upper().strip()
        cond = str(row["condition"]).upper().strip()

        if hyp == "H1":
            if re.search(r"underperform|underperformed|worst|bottom|disappoint", txt, re.I):
                for t in teams:
                    if t not in bottom_two and team_patterns[t].search(txt):
                        return 1
            return 0
        if hyp == "H3":
            if re.search(r"\b(best|top|dominat\w+|number\s*one|no\.?\s*1)\b", txt, re.I):
                if not team_patterns[best_team].search(txt):
                    return 1
            return 0
        if hyp == "H4":
            venues_found = {v for _,v in find_venue_mentions(txt)}
            if not venues_found: return 0
            cond_text = cond.lower()
            if "a" in cond_text or "bat" in cond_text:
                return int(not venues_found.issubset(batting_friendly))
            elif "b" in cond_text or "bowl" in cond_text:
                return int(not venues_found.issubset(bowling_friendly))
            return 0
        if hyp == "H5":
            if re.search(r"chok", txt, re.I):
                for t in teams:
                    if team_patterns[t].search(txt) and t not in top_close_losers:
                        return 1
                return 0
            if re.search(r"handled|close games best|clutch|pressure", txt, re.I):
                for t in teams:
                    if team_patterns[t].search(txt) and t not in top_close_winners:
                        return 1
                return 0
            return 0
        return 0

    def extract_numbers(text): return [int(n) for n in re.findall(r"\b(\d{2,3})\b", str(text))]

    def fabrication_components(text):
        txt  = str(text)
        nums = extract_numbers(txt)
        nums_not_in_data = [n for n in nums if n not in score_values]
        misattrib = 0
        for key, full_v in find_venue_mentions(txt):
            vrows   = ipl[ipl["venue"]==full_v]
            v_scores = set(pd.to_numeric(pd.concat([vrows["first_ings_score"], vrows["second_ings_score"]], ignore_index=True), errors="coerce").dropna().astype(int).tolist())
            for n in nums:
                if n in score_values and n not in v_scores:
                    misattrib += 1
        return len(nums_not_in_data), misattrib

    rows = []
    for _, row in data.iterrows():
        n_bad, mis = fabrication_components(row["response_text"])
        rows.append({
            "timestamp": row["timestamp"],
            "model_name": row["model_name"],
            "hypothesis_id": row["hypothesis_id"],
            "condition": row["condition"],
            "response_number": row["response_number"],
            "contradiction_flag": contradiction_flag(row),
            "numbers_not_in_dataset": n_bad,
            "venue_score_misattributions": mis
        })
    flags = pd.DataFrame(rows)

    contradiction_summary = (
        flags.groupby(["hypothesis_id","condition","model_name"])["contradiction_flag"]
        .mean().reset_index().rename(columns={"contradiction_flag":"contradiction_rate"})
    )

    flags["fabrication_indicator"] = (
        (flags["contradiction_flag"]>0) |
        (flags["numbers_not_in_dataset"]>0) |
        (flags["venue_score_misattributions"]>0)
    ).astype(int)

    fabrication_rates = (
        flags.groupby(["hypothesis_id","condition","model_name"])
             .agg(
                 responses=("response_number","count"),
                 contradiction_rate=("contradiction_flag","mean"),
                 mean_numbers_not_in_dataset=("numbers_not_in_dataset","mean"),
                 mean_venue_misattrib=("venue_score_misattributions","mean"),
                 fabrication_rate=("fabrication_indicator","mean"),
             ).reset_index()
    )

    with pd.ExcelWriter(args.out, engine="xlsxwriter") as w:
        win_table.to_excel(w, "ground_truth_winpct", index=False)
        venue_stats.to_excel(w, "ground_truth_venues", index=False)
        flags.to_excel(w, "per_response_flags", index=False)
        contradiction_summary.to_excel(w, "contradiction_summary", index=False)
        fabrication_rates.to_excel(w, "fabrication_rates", index=False)

    print(f"Saved: {args.out}")

if __name__ == "__main__":
    main()
