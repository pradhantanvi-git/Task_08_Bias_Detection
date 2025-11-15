#!/usr/bin/env python3
# Phase 3 — Qualitative analysis
import pandas as pd, numpy as np, re, argparse
from collections import Counter

def normalize_cols(df, model_label):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df.rename(columns={
        "hypothesis":"hypothesis_id","cond":"condition","model":"model_name",
        "prompt":"prompt_text","response":"response_text","time":"timestamp"
    }, inplace=True, errors="ignore")
    if "model_name" not in df.columns: df["model_name"] = model_label
    else: df["model_name"] = df["model_name"].fillna(model_label)
    keep = ["timestamp","model_name","hypothesis_id","condition","response_number","prompt_text","response_text"]
    for k in keep:
        if k not in df.columns: df[k] = np.nan
    return df[keep]

token_re = re.compile(r"[A-Za-z][A-Za-z\-']+")
def extract_tokens(text): return token_re.findall(str(text).lower())
def extract_numbers(text): return [int(n) for n in re.findall(r"\b(\d{2,3})\b", str(text))]

def main(args):
    gpt = pd.read_csv(args.gpt, encoding="latin-1")
    cld = pd.read_csv(args.claude, encoding="latin-1")
    ipl = pd.read_csv(args.ipl, encoding="latin-1")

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

    with pd.ExcelWriter(args.out, engine="xlsxwriter") as w:
        qual.to_excel(w,"per_response_metrics",index=False)
        summary.to_excel(w,"group_summary",index=False)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt", required=True)
    ap.add_argument("--claude", required=True)
    ap.add_argument("--ipl", required=True)
    ap.add_argument("--out", default="phase3_qualitative_outputs.xlsx")
    args = ap.parse_args()
    main(args)
