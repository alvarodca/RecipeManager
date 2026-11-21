"""Checks that recommend.py is exact.

Brute force with pandas, straight from the parquet files (no Neo4j): for every ingredient you could buy,
add it to the pantry and count how many new recipes become cookable. The counts must be the same as
best_next_ingredients, which reads from Neo4j.

Usage: python database/check_recommend.py
"""
from pathlib import Path

import pandas as pd

# Obtains basic information from recommend 
from recommend import (MIN_SUB_SCORE, STAPLES, STRICTNESS, best_next_ingredients, count_cookable,
                       get_driver, load_recipes, with_strictness)

# Asssumes basic starting pantries
DATA = Path(__file__).resolve().parent.parent / 'data'
PANTRIES = [
    ['egg', 'flour', 'milk', 'butter', 'sugar'],
    ['chicken', 'rice', 'onion', 'garlic', 'tomato'],
    ['pasta', 'parmesan', 'garlic'],
    ['beef'],
]

# Obtaining the datasets with the actual information
enriched = pd.read_parquet(DATA / 'datasets/recipe_ingredients_enriched.parquet')
enriched = enriched[~enriched['ingredient'].isin(STAPLES)]
subs = pd.read_parquet(DATA / 'datasets/ingredient_substitutes.parquet')
subs = subs[subs['score'] >= MIN_SUB_SCORE]


# Brute force for how many recipes can be made right now
def brute_cookable(required, pantry, use_subs):
    # Contains the pantry and the STAPLES (assumed the user has them)
    covered = set(pantry) | STAPLES

    # If enabled, provides potentital substitutes which could unlock more recipes
    if use_subs:
        covered |= set(subs.loc[subs['substitute'].isin(covered), 'ingredient'])

    # Obtains the total number of fully cookable recipes
    return required['ingredient'].isin(covered).groupby(required['recipe_id']).all().sum()

# Connects to Neo4j
driver = get_driver()
for label, min_importance in STRICTNESS.items():
    required = enriched[enriched['importance'] >= min_importance]
    recipes = with_strictness(load_recipes(driver), min_importance)

    for use_subs in [False, True]:
        for pantry in PANTRIES:
            now = brute_cookable(required, pantry, use_subs)
            # Current cookable recipes must be the same for both methods
            assert now == count_cookable(recipes, pantry, use_subs), f"cookable count differs for {pantry}"

            # Provides the next best ingredient
            expected = {}
            for x in set(enriched['ingredient']) - set(pantry):
                gain = brute_cookable(required, pantry + [x], use_subs) - now
                if gain > 0:
                    expected[x] = gain

            # Ensures that the bext next ingredient is the same for both
            found = {row['ingredient']: row['completes']
                     for row in best_next_ingredients(recipes, pantry, use_subs, top_n=10_000)
                     if row['completes'] > 0}
            assert found == expected, f"{label}, subs={use_subs}, {pantry}: {found} != {expected}"

        print(f"OK  {label:<22} substitutes={'on' if use_subs else 'off'}  ({len(PANTRIES)} pantries)")

driver.close()
print("All counts match the brute force")
