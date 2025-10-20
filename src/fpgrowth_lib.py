import pandas as pd
from mlxtend.frequent_patterns import fpgrowth, association_rules
from metrics import timer

def run(df, minsup, minconf):
    with timer() as t:
        freq = fpgrowth(df.astype(bool), min_support=minsup, use_colnames=True)
        raw = association_rules(freq, metric="confidence", min_threshold=minconf)
        rules = pd.DataFrame({
            "antecedent": raw["antecedents"].apply(lambda s: tuple(sorted(s))),
            "consequent": raw["consequents"].apply(lambda s: tuple(sorted(s))),
            "support": raw["support"],
            "confidence": raw["confidence"]
        })
    return freq, rules, t()