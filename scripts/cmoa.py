import pandas as pd

# 1. Load (use the raw download link or a local path)
URL = "https://github.com/roll/collection/raw/master/cmoa.csv"
df = pd.read_csv(URL, dtype=str)   # dtype=str avoids number/date mangling

print("Rows:", len(df))
print("Columns:", list(df.columns))   # check this output against KEEP below

# 2. Columns to keep (edit to match the printed column list)
KEEP = [
    "title",
    "full_name",          # the artist
    "nationality",
    "creation_date",
    "medium",
    "classification",
    "item_width",
    "item_height",
    "accession_number",   # short, handy as an ID instead of the long URL
]
KEEP = [c for c in KEEP if c in df.columns]
missing = [c for c in ["title", "full_name", "medium"] if c not in KEEP]
if missing:
    print("Warning: not found:", missing)

slim = df[KEEP].copy()

# 3. Clean text: collapse newlines/extra spaces, turn pipe lists into "; "
for col in slim.columns:
    slim[col] = (
        slim[col]
        .fillna("")
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.replace(" | ", "; ", regex=False)
        .str.replace("|", "; ", regex=False)
    )

# 4. Merge width/height into one "size" field
if {"item_width", "item_height"} <= set(slim.columns):
    def size(r):
        if r["item_width"] and r["item_height"]:
            return f'{r["item_height"]} x {r["item_width"]} in'
        return ""
    slim["size"] = slim.apply(size, axis=1)
    slim = slim.drop(columns=["item_width", "item_height"])

# 5. Drop rows with no title
slim = slim[slim["title"] != ""]

# 6. Save as CSV and as one-line-per-record text
slim.to_csv("cmoa_slim.csv", index=False)

with open("cmoa_slim.txt", "w", encoding="utf-8") as f:
    f.write(" | ".join(slim.columns) + "\n")
    for _, row in slim.iterrows():
        f.write(" | ".join(row.values) + "\n")

# 7. Rough size check (about 4 characters per token)
with open("cmoa_slim.txt", encoding="utf-8") as f:
    chars = len(f.read())
print(f"Rows: {len(slim)}, approx tokens: {chars // 4:,}")