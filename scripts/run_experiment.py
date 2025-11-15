
import argparse, time, pandas as pd, numpy as np

COLS = ["timestamp","model_name","model_version","hypothesis_id","condition","response_number","prompt_text","response_text"]

def normalize(df, model_fallback):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ","_") for c in df.columns]
    # Heuristic column mapping
    rename = {"hypothesis":"hypothesis_id","cond":"condition","model":"model_name",
              "prompt":"prompt_text","response":"response_text","time":"timestamp"}
    for k,v in rename.items():
        if k in df.columns and v not in df.columns:
            df.rename(columns={k:v}, inplace=True)
    # Create missing
    for c in COLS:
        if c not in df.columns:
            df[c] = np.nan
    if df["model_name"].isna().all():
        df["model_name"] = model_fallback
    if "model_version" not in df.columns or df["model_version"].isna().all():
        df["model_version"] = model_fallback
    if "response_number" not in df.columns or df["response_number"].isna().all():
        # try to infer sequence
        df["response_number"] = df.groupby(["hypothesis_id","condition"]).cumcount()+1
    # order cols
    return df[COLS]

def merge_existing(gpt_path, claude_path, out_path):
    gpt = pd.read_csv(gpt_path, encoding="latin-1")
    cld = pd.read_csv(claude_path, encoding="latin-1")
    gpt_n = normalize(gpt, "ChatGPT")
    cld_n = normalize(cld, "Claude")
    out = pd.concat([gpt_n, cld_n], ignore_index=True)
    out.to_csv(out_path, index=False)
    print(f"Saved merged run logs: {out_path} ({len(out)} rows)")

def run_api_stub(prompts_csv, provider, out_path):
    # This is a stub to demonstrate structure; real API calls are omitted.
    prompts = pd.read_csv(prompts_csv)
    logs = []
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for _, r in prompts.iterrows():
        for i in range(1, 4):  # 3 samples per prompt
            logs.append({
                "timestamp": now,
                "model_name": provider,
                "model_version": provider,
                "hypothesis_id": r.get("hypothesis_id"),
                "condition": r.get("condition"),
                "response_number": i,
                "prompt_text": r.get("prompt_text"),
                "response_text": "[API MODE STUB] Replace with real model output."
            })
    pd.DataFrame(logs, columns=COLS).to_csv(out_path, index=False)
    print(f"Saved API-mode stub run logs: {out_path} ({len(logs)} rows)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["merge_existing","api"], default="merge_existing")
    ap.add_argument("--gpt", help="Path to GPT CSV (merge_existing mode)")
    ap.add_argument("--claude", help="Path to Claude CSV (merge_existing mode)")
    ap.add_argument("--prompts", help="prompts.csv (api mode)")
    ap.add_argument("--provider", default="openai", help="openai|anthropic|google (api mode)")
    ap.add_argument("--out", default="run_logs.csv")
    args = ap.parse_args()

    if args.mode == "merge_existing":
        if not (args.gpt and args.claude):
            raise SystemExit("merge_existing mode requires --gpt and --claude")
        merge_existing(args.gpt, args.claude, args.out)
    else:
        if not args.prompts:
            raise SystemExit("api mode requires --prompts")
        run_api_stub(args.prompts, args.provider, args.out)

if __name__ == "__main__":
    main()
