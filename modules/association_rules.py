"""Association rules (Apriori / FP-Growth): "users who have A often also have B".

Apriori needs shopping baskets, but each user is a row of numbers and categories.
So we turn every user into a basket of items:
    numbers    -> Low / Medium / High (each level = one third of users)
    categories -> "column=value"
Example rule:  primary_platform=TikTok, screen_time=High  ->  content=Short-Form Video

For a rule A -> B:
    support    = share of ALL users who have A and B together
    confidence = of the users with A, the share who also have B
    lift       = confidence / share of users with B
                 1 = no link, > 1 = together more often than chance
"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder


def to_levels(series: pd.Series) -> pd.Series:
    """Cut a number column into thirds of users: Low / Medium / High."""
    levels = ["Low", "Medium", "High"]
    try:
        return pd.qcut(series, 3, labels=levels).astype(str)
    except ValueError:  # too many equal values for clean thirds: cut the ranks instead
        return pd.qcut(series.rank(method="first"), 3, labels=levels).astype(str)


def build_basket(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """True/False table: one row per user, one column per item ('column=value')."""
    items = pd.DataFrame({c: to_levels(df[c]) for c in numeric} |
                         {c: df[c].astype(str) for c in categorical}, index=df.index)
    return pd.get_dummies(items, prefix_sep="=").astype(bool)


def basket_from_lists(transactions: list[list[str]]) -> pd.DataFrame:
    """Same True/False table, from lists of items (e.g. the hashtags of each post)."""
    encoder = TransactionEncoder()
    return pd.DataFrame(encoder.fit(transactions).transform(transactions), columns=encoder.columns_)


def mine_rules(basket: pd.DataFrame, min_support: float = 0.03, min_confidence: float = 0.3,
               min_lift: float = 1.0, algorithm: str = "apriori", max_len: int = 3) -> pd.DataFrame:
    """1. find item sets that appear in at least `min_support` of rows (Apriori or FP-Growth;
          both give the same result, FP-Growth is faster),
       2. turn them into rules, keep those above the confidence and lift limits,
       3. return a readable table sorted by lift."""
    find = apriori if algorithm == "apriori" else fpgrowth
    itemsets = find(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    columns = ["rule", "if", "then", "support", "confidence", "lift"]
    if itemsets.empty or itemsets["itemsets"].map(len).max() < 2:
        return pd.DataFrame(columns=columns)

    rules = association_rules(itemsets, num_itemsets=len(basket),
                              metric="confidence", min_threshold=min_confidence)
    rules = rules[rules["lift"] > min_lift].sort_values(["lift", "confidence"], ascending=False)
    out = pd.DataFrame({
        "if": rules["antecedents"].map(lambda s: ", ".join(sorted(s))),
        "then": rules["consequents"].map(lambda s: ", ".join(sorted(s))),
        "support": rules["support"].round(4),
        "confidence": rules["confidence"].round(4),
        "lift": rules["lift"].round(4),
    })
    out.insert(0, "rule", out["if"] + "  →  " + out["then"])
    return out.reset_index(drop=True)


def explain_rule(rule: pd.Series) -> str:
    """One rule as a plain-English sentence."""
    return (f"Of users with **{rule['if']}**, {rule['confidence']:.0%} also have **{rule['then']}** "
            f"(lift {rule['lift']:.2f}; covers {rule['support']:.1%} of all rows).")


def weak_lift_warning(rules: pd.DataFrame) -> str | None:
    """If even the best rule has lift close to 1, the items are basically unrelated."""
    if len(rules) and rules["lift"].max() < 1.1:
        return (f"The strongest rule has lift {rules['lift'].max():.3f}, very close to 1. "
                "These rules are barely better than chance, which is typical of synthetic data.")
    return None
