"""Task A: "What can I cook, and what should I buy next?"

Given a pantry (list of ingredient names):
  1. rank_recipes          -> recipes you can cook or almost cook
  2. best_next_ingredient  -> the ingredient that completes the most recipes
  3. shopping_list         -> greedy top 3 ingredients to buy

Rules:
  - An ingredient is required in a recipe if its importance is >= 0.7
  - Staples (salt, black pepper, oil, water, ice) are always assumed to be in the pantry

Usage: python database/recommend.py egg flour milk
"""
import os
import sys

from dotenv import load_dotenv
from neo4j import GraphDatabase

MIN_IMPORTANCE = 0.7
MAX_MISSING = 2


def get_driver():
    load_dotenv()
    return GraphDatabase.driver(os.environ['NEO4J_URI'],
                                auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']))


def run(driver, query, **params):
    """Runs a Cypher query and returns the rows as a list of dicts"""
    records, _, _ = driver.execute_query(query, **params)
    return [record.data() for record in records]


def clean(pantry):
    return [name.strip().lower() for name in pantry]


def list_ingredients(driver):
    rows = run(driver, '''
        MATCH (i:Ingredient {is_staple: false})
        RETURN i.name AS name ORDER BY name
    ''')
    return [row['name'] for row in rows]


def rank_recipes(driver, pantry, max_missing=MAX_MISSING):
    """Recipes where you have at least one required ingredient and miss at most max_missing"""
    return run(driver, '''
        MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
        WHERE c.importance >= $min_importance
        WITH r, collect(i.name) AS required
        WITH r, required,
             [x IN required WHERE x IN $pantry] AS have,
             [x IN required WHERE NOT x IN $pantry] AS missing
        WHERE size(have) > 0 AND size(missing) <= $max_missing
        RETURN r.name AS recipe, have, missing, size(required) AS n_required
        ORDER BY size(missing), toFloat(size(have)) / size(required) DESC, recipe
    ''', pantry=clean(pantry), min_importance=MIN_IMPORTANCE, max_missing=max_missing)


def best_next_ingredient(driver, pantry, top_n=1):
    """Ingredients that complete the most recipes (recipes where it is the only missing one).
    Ties are broken by the recipes where it is one of the 2 missing ingredients."""
    return run(driver, '''
        MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
        WHERE c.importance >= $min_importance
        WITH r, [x IN collect(i.name) WHERE NOT x IN $pantry] AS missing
        WHERE size(missing) IN [1, 2]
        UNWIND missing AS ingredient
        WITH ingredient,
             sum(CASE WHEN size(missing) = 1 THEN 1 ELSE 0 END) AS completes,
             sum(CASE WHEN size(missing) = 2 THEN 1 ELSE 0 END) AS nearly,
             collect(CASE WHEN size(missing) = 1 THEN r.name END) AS unlocked
        RETURN ingredient, completes, nearly, unlocked
        ORDER BY completes DESC, nearly DESC, ingredient
        LIMIT $top_n
    ''', pantry=clean(pantry), min_importance=MIN_IMPORTANCE, top_n=top_n)


def count_cookable(driver, pantry):
    """Number of recipes with no required ingredient missing"""
    rows = run(driver, '''
        MATCH (r:Recipe)
        OPTIONAL MATCH (r)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
        WHERE c.importance >= $min_importance AND NOT i.name IN $pantry
        WITH r, count(i) AS n_missing
        WHERE n_missing = 0
        RETURN count(r) AS n
    ''', pantry=clean(pantry), min_importance=MIN_IMPORTANCE)
    return rows[0]['n']


def shopping_list(driver, pantry, k=3):
    """Greedy: buy the best ingredient, add it to the pantry, repeat k times"""
    pantry = clean(pantry)
    steps = []
    for step in range(1, k + 1):
        best = best_next_ingredient(driver, pantry)
        if not best or best[0]['completes'] + best[0]['nearly'] == 0:
            break
        best = best[0]
        pantry = pantry + [best['ingredient']]
        best['step'] = step
        best['cookable_total'] = count_cookable(driver, pantry)
        steps.append(best)
    return steps


if __name__ == '__main__':
    pantry = sys.argv[1:] or ['egg', 'flour', 'milk']
    driver = get_driver()

    print(f"Pantry: {', '.join(pantry)} (+ staples)")
    print(f"Can cook now: {count_cookable(driver, pantry)} recipes\n")

    print("Recipes you can cook or almost cook:")
    for row in rank_recipes(driver, pantry)[:15]:
        missing = ', '.join(row['missing']) or '-'
        print(f"  {row['recipe']:<40} have {len(row['have'])}/{row['n_required']}  missing: {missing}")

    print("\nBest next ingredient:")
    for row in best_next_ingredient(driver, pantry):
        print(f"  {row['ingredient']}: completes {row['completes']} recipes {row['unlocked']}")

    print("\nShopping list:")
    for row in shopping_list(driver, pantry):
        print(f"  {row['step']}. {row['ingredient']:<20} +{row['completes']} recipes, {row['cookable_total']} cookable in total")

    driver.close()
