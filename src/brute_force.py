from itertools import combinations
import pandas as pd
from metrics import timer

def _support(itemset, transactions):
    return sum(1 for t in transactions if all(i in t for i in itemset)) / len(transactions)

def _all_nonempty_proper_subsets(items):
    for r in range(1, len(items)):
        for comb in combinations(items, r):
            yield comb

def frequent_itemsets(transactions, minsup):
    items = sorted({i for t in transactions for i in t})
    all_freq = []
    k = 1
    while True:
        cand = list(combinations(items, k))
        freq_k = [(c, _support(c, transactions)) for c in cand if _support(c, transactions) >= minsup]
        if not freq_k:
            break
        all_freq.extend(freq_k)
        k += 1
    return pd.DataFrame([{"itemset": c, "support": s} for c, s in all_freq])

def association_rules(transactions, fi_df, minconf):
    rules = []
    for _, row in fi_df.iterrows():
        items = tuple(row["itemset"])
        s_xy = row["support"]
        if len(items) < 2:
            continue
        for A in _all_nonempty_proper_subsets(items):
            B = tuple(sorted(set(items) - set(A)))
            s_x = _support(A, transactions)
            conf = s_xy / s_x if s_x > 0 else 0
            if conf >= minconf:
                rules.append({
                    "antecedent": A,
                    "consequent": B,
                    "support": s_xy,
                    "confidence": conf
                })
    return pd.DataFrame(rules) if rules else pd.DataFrame(columns=["antecedent", "consequent", "support", "confidence"])

def run(transactions, minsup, minconf):
    with timer() as t:
        fi = frequent_itemsets(transactions, minsup)
        rules = association_rules(transactions, fi, minconf)
    return fi, rules, t()