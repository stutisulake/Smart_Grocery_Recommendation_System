import pandas as pd
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Load & parse dataset ──────────────────────────────────
def load_transactions():
    df = pd.read_csv("dataset.csv").dropna()
    transactions = []
    for row in df["Items"]:
        items = [i.strip() for i in str(row).replace('"', '').split(",") if i.strip()]
        transactions.append(items)
    return transactions


# ── 1. Frequency-Based (Co-occurrence) ───────────────────
def freq_recommendations(cart_items, transactions, top_n=5):
    cart_lower = [c.lower() for c in cart_items]
    co = {}
    for t in transactions:
        t_lower = [i.lower() for i in t]
        if any(c in t_lower for c in cart_lower):
            for item in t:
                if item.lower() not in cart_lower:
                    co[item] = co.get(item, 0) + 1
    if not co:
        return []
    return sorted(co, key=co.get, reverse=True)[:top_n]


# ── 2. Cosine Similarity (Item-Item) ─────────────────────
def cosine_recommendations(cart_items, transactions, top_n=5):
    mlb = MultiLabelBinarizer()
    matrix = mlb.fit_transform(transactions)
    all_items = list(mlb.classes_)

    # Build a "cart vector" — 1 for each item in cart
    cart_vec = np.zeros((1, len(all_items)))
    found = False
    for item in cart_items:
        if item in all_items:
            cart_vec[0, all_items.index(item)] = 1
            found = True

    if not found:
        return []

    # Compute cosine similarity between cart vector and each transaction
    sims = cosine_similarity(cart_vec, matrix)[0]

    # Weight items by similarity score
    scores = {}
    for sim, transaction in zip(sims, transactions):
        if sim > 0:
            for item in transaction:
                if item not in cart_items:
                    scores[item] = scores.get(item, 0) + float(sim)

    if not scores:
        return []
    return sorted(scores, key=scores.get, reverse=True)[:top_n]


# ── 3. Association Rules (Apriori-style, pure pandas) ────
def association_recommendations(cart_items, transactions, top_n=5, min_support=0.05):
    n = len(transactions)
    cart_set = set(i.lower() for i in cart_items)

    # Count support for each item pair
    pair_count = {}
    item_count = {}

    for t in transactions:
        t_set = set(i.lower() for i in t)
        t_orig = {i.lower(): i for i in t}
        for item in t:
            item_count[item.lower()] = item_count.get(item.lower(), 0) + 1
        for cart_item in cart_set:
            if cart_item in t_set:
                for item in t:
                    if item.lower() not in cart_set:
                        key = (cart_item, item.lower())
                        pair_count[key] = pair_count.get(key, 0) + 1

    if not pair_count:
        return []

    # Compute confidence: P(item | cart_item)
    confidence = {}
    for (cart_item, item), count in pair_count.items():
        denom = item_count.get(cart_item, 1)
        conf = count / denom
        # Get original casing
        for t in transactions:
            for ti in t:
                if ti.lower() == item:
                    confidence[ti] = max(confidence.get(ti, 0), conf)
                    break

    if not confidence:
        return []
    return sorted(confidence, key=confidence.get, reverse=True)[:top_n]


# ── 4. TF-IDF Style (Item Rarity Weighting) ──────────────
def tfidf_recommendations(cart_items, transactions, top_n=5):
    n = len(transactions)
    cart_lower = set(c.lower() for c in cart_items)

    # IDF: items that appear in fewer transactions are more "unique"
    doc_freq = {}
    for t in transactions:
        seen = set()
        for item in t:
            k = item.lower()
            if k not in seen:
                doc_freq[k] = doc_freq.get(k, 0) + 1
                seen.add(k)

    idf = {item: np.log((n + 1) / (freq + 1)) for item, freq in doc_freq.items()}

    # Score co-occurring items by TF-IDF weight
    scores = {}
    orig_map = {}
    for t in transactions:
        t_lower = [i.lower() for i in t]
        for i, il in zip(t, t_lower):
            orig_map[il] = i
        if any(c in t_lower for c in cart_lower):
            for item, il in zip(t, t_lower):
                if il not in cart_lower:
                    tf = t_lower.count(il)
                    scores[il] = scores.get(il, 0) + tf * idf.get(il, 1)

    if not scores:
        return []

    top = sorted(scores, key=scores.get, reverse=True)[:top_n]
    return [orig_map.get(k, k) for k in top]


# ── Master function ───────────────────────────────────────
def generate_recommendations(cart_items):
    """Returns top 5 using frequency-based (default for main use)."""
    transactions = load_transactions()
    return freq_recommendations(cart_items, transactions, top_n=5)


def generate_all_recommendations(cart_items):
    """Returns recommendations from all 4 ML/AI methods."""
    transactions = load_transactions()
    return {
        "frequency":   freq_recommendations(cart_items, transactions),
        "cosine":      cosine_recommendations(cart_items, transactions),
        "association": association_recommendations(cart_items, transactions),
        "tfidf":       tfidf_recommendations(cart_items, transactions),
    }
