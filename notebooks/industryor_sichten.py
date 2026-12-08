"""IndustryOR sichten (David). Als Skript oder Zelle für Zelle in Jupyter ausführen.

Lädt die 100 Probleme, filtert die einfachen und zeigt Text + Musterlösung.
Die ausgewählten Probleme werden dann von Hand als JSON in datasets/ formuliert.
"""
from datasets import load_dataset

ds = load_dataset("CardinalOperations/IndustryOR", split="test").to_pandas()
print(ds["difficulty"].value_counts())

easy = ds[ds["difficulty"] == "Easy"]
for _, row in easy.iterrows():
    print("=" * 100)
    print(f"ID {row['id']} | Musterlösung: {row['en_answer']}")
    print(row["en_question"])
