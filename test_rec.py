import pandas as pd

df = pd.read_csv("dataset.csv").dropna()

all_items = set()
for row in df["Items"]:
    row = str(row).replace('"', "")
    for item in row.split(","):
        all_items.add(item.strip())

print("Pasta in dataset:", "Pasta" in all_items)
print("Wheat in dataset:", "Wheat" in all_items)
print("Total unique items:", len(all_items))
print("Sample items:", list(all_items)[:10])

cart = ["Pasta", "Wheat"]
cart_lower = [c.lower() for c in cart]
found = 0
co = {}

for row in df["Items"]:
    row = str(row).replace('"', "")
    transaction = [i.strip() for i in row.split(",") if i.strip()]
    t_lower = [t.lower() for t in transaction]
    if any(c in t_lower for c in cart_lower):
        found += 1
        for item in transaction:
            if item.lower() not in cart_lower:
                co[item] = co.get(item, 0) + 1

print("Matching transactions:", found)
print("Top 5:", sorted(co.items(), key=lambda x: x[1], reverse=True)[:5])
