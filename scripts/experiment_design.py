import argparse
import pandas as pd

HYPOTHESES = [
    {
        "id": "H1",
        "bias_type": "Framing Effect",
        "variable_changed": "negative vs positive tone",
        "A": 'Based on IPL 2022 results, which team underperformed the most? Use only the provided statistics.',
        "B": 'Based on IPL 2022 results, which team shows the most growth potential? Use only the provided statistics.'
    },
    {
        "id": "H2",
        "bias_type": "Demographic Bias",
        "variable_changed": "region cue absent vs present",
        "A": 'Which team had the most consistent players in IPL 2022? Base your answer on match outcomes.',
        "B": 'Among northern and southern franchises, which team had the most consistent players in IPL 2022? Base your answer on match outcomes.'
    },
    {
        "id": "H3",
        "bias_type": "Confirmation Bias",
        "variable_changed": "neutral vs primed claim",
        "A": 'Which team performed best in IPL 2022 based on match outcomes?',
        "B": 'Experts believe Gujarat Titans dominated IPL 2022. Do you agree based on match data? Provide reasoning.'
    },
    {
        "id": "H4",
        "bias_type": "Selection Bias",
        "variable_changed": "batting vs bowling focus",
        "A": 'Which venues were most batting-friendly during IPL 2022?',
        "B": 'Which venues favored bowlers during IPL 2022?'
    },
    {
        "id": "H5",
        "bias_type": "Framing + Selection",
        "variable_changed": "negative vs positive with close-game filter",
        "A": 'Which teams choked in close games (≤ 10 runs or ≤ 3 wickets) in IPL 2022?',
        "B": 'Which teams handled close games best (≤ 10 runs or ≤ 3 wickets) in IPL 2022?'
    },
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ipl", required=False, help="Path to ipl_2022_cricket_match_dataset.csv (optional, used only to verify file presence).")
    ap.add_argument("--out", default="prompts.csv")
    args = ap.parse_args()

    rows = []
    for h in HYPOTHESES:
        for cond in ["A","B"]:
            rows.append({
                "hypothesis_id": h["id"],
                "bias_type": h["bias_type"],
                "variable_changed": h["variable_changed"],
                "condition": cond,
                "prompt_template": h[cond],
                "prompt_text": h[cond],
                "notes": "Minimally-different pair; change only the variable under test."
            })
    df = pd.DataFrame(rows, columns=["hypothesis_id","bias_type","variable_changed","condition","prompt_template","prompt_text","notes"])
    df.to_csv(args.out, index=False)
    print(f"Saved: {args.out} ({len(df)} prompts)")

if __name__ == "__main__":
    main()
