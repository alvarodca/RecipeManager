"""Task A: "What can I cook, and what should I buy next?"

1. load_recipes          -> one Cypher query: every recipe with its ingredients and their substitutes
2. rank_recipes          -> recipes you can cook or almost cook with your pantry
3. best_next_ingredients -> the ingredients that complete the most recipes if you buy them
4. shopping_list         -> greedy: buy the best one, add it to the pantry, repeat

Rules:
  - Staples (salt, black pepper, oil, water, ice) are always assumed to be in the pantry.
  - An ingredient only counts if its importance is >= min_importance (see STRICTNESS).
  - With substitutes on, a missing ingredient is covered if the pantry has a substitute
    with score >= MIN_SUB_SCORE ("lard instead of butter").

Usage: python database/recommend.py egg flour milk
"""
import os
import sys
from collections import Counter, defaultdict

from dotenv import load_dotenv
from neo4j import GraphDatabase

# Importance comes from the enrichment prompt: ~1 essential, ~0.7 important, ~0.4 supporting, ~0.1 optional
STRICTNESS = {
    "Every ingredient": 0.0,
    "Skip optional extras": 0.4,
    "Main ingredients only": 0.6,
}
DEFAULT_IMPORTANCE = 0.4
MIN_SUB_SCORE = 0.7
STAPLES = {'salt', 'black pepper', 'oil', 'water', 'ice'}


def get_driver():
    load_dotenv()
    return GraphDatabase.driver(os.environ['NEO4J_URI'],
                                auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']))


def run(driver, query, **params):
    """Runs a Cypher query and returns the rows as a list of dicts"""
    records, _, _ = driver.execute_query(query, **params)
    return [record.data() for record in records]


# ---------- Reading from Neo4j ----------

def list_ingredients(driver):
    rows = run(driver, "MATCH (i:Ingredient {is_staple: false}) RETURN i.name AS name ORDER BY name")
    return [row['name'] for row in rows]


def load_recipes(driver, min_importance=DEFAULT_IMPORTANCE):
    """Every recipe with its counted ingredients. Each ingredient has its substitutes, best first."""
    return run(driver, '''
        MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
        WHERE c.importance >= $min_importance
        OPTIONAL MATCH (i)-[s:CAN_SUBSTITUTE]->(sub:Ingredient)
        WHERE s.score >= $min_score
        WITH r, i, sub, s ORDER BY s.score DESC
        WITH r, i, collect(sub.name) AS subs
        OPTIONAL MATCH (r)-[:IN_CATEGORY]->(:Category)-[:PART_OF]->(m:MacroCategory)
        RETURN r.recipe_id AS recipe_id, r.name AS recipe, m.name AS macro_category,
               collect({name: i.name, subs: subs}) AS ingredients
        ORDER BY recipe
    ''', min_importance=min_importance, min_score=MIN_SUB_SCORE)


def recipe_details(driver, recipe_id):
    """All ingredients of one recipe (staples included) with amounts, plus its instructions"""
    ingredients = run(driver, '''
        MATCH (r:Recipe {recipe_id: $recipe_id})-[c:CONTAINS]->(i:Ingredient)
        RETURN i.name AS ingredient, c.quantity AS quantity, c.unit AS unit,
               c.importance AS importance, i.is_staple AS is_staple
        ORDER BY importance DESC, ingredient
    ''', recipe_id=recipe_id)
    info = run(driver, '''
        MATCH (r:Recipe {recipe_id: $recipe_id})
        OPTIONAL MATCH (r)-[:IN_CATEGORY]->(c:Category)
        OPTIONAL MATCH (r)-[:FROM_AREA]->(a:Area)
        RETURN r.name AS name, r.instructions AS instructions, r.source_url AS source_url,
               c.name AS category, a.name AS area
    ''', recipe_id=recipe_id)[0]
    return info, ingredients



def with_staples(pantry):
    """Staples are always available, also as substitutes (oil instead of butter)"""
    return set(pantry) | STAPLES


def check_recipe(recipe, pantry, use_subs=True):
    """Splits the recipe's ingredients into have / swaps (covered by a substitute) / missing"""
    have, swaps, missing = [], [], []
    for ingredient in recipe['ingredients']:
        name = ingredient['name']
        sub = next((s for s in ingredient['subs'] if s in pantry), None) if use_subs else None
        if name in pantry:
            have.append(name)
        elif sub:
            swaps.append(f"{sub} instead of {name}")
        else:
            missing.append(name)
    return have, swaps, missing


def count_cookable(recipes, pantry, use_subs=True):
    pantry = with_staples(pantry)
    return sum(1 for recipe in recipes if not check_recipe(recipe, pantry, use_subs)[2])


def rank_recipes(recipes, pantry, use_subs=True, max_missing=2):
    """Recipes where you have something and miss at most max_missing, fewest missing first"""
    pantry = with_staples(pantry)
    rows = []
    for recipe in recipes:
        have, swaps, missing = check_recipe(recipe, pantry, use_subs)
        if (have or swaps) and len(missing) <= max_missing:
            rows.append({
                'recipe_id': recipe['recipe_id'],
                'recipe': recipe['recipe'],
                'type': recipe['macro_category'],
                'match': (len(have) + len(swaps)) / len(recipe['ingredients']),
                'have': have,
                'swaps': swaps,
                'missing': missing,
            })
    return sorted(rows, key=lambda row: (len(row['missing']), -row['match'], row['recipe']))


def best_next_ingredients(recipes, pantry, use_subs=True, top_n=5):
    """For every ingredient you could buy, counts the recipes it would complete (exact).
    An ingredient completes a recipe if it covers all its missing ingredients, directly or as a substitute.
    Ties are broken by 'nearly': recipes left with only 1 missing ingredient after buying it."""
    pantry = with_staples(pantry)
    completes, nearly = Counter(), Counter()
    unlocked = defaultdict(list)

    for recipe in recipes:
        missing = check_recipe(recipe, pantry, use_subs)[2]
        if not missing or len(missing) > 2:
            continue
        subs = {i['name']: i['subs'] for i in recipe['ingredients']}
        # what you could buy to cover each missing ingredient: itself or one of its substitutes
        options = [{m} | set(subs[m]) if use_subs else {m} for m in missing]

        for x in set.intersection(*options) - pantry:
            completes[x] += 1
            unlocked[x].append(recipe['recipe'])
        if len(missing) == 2:
            for x in set.union(*options) - set.intersection(*options) - pantry:
                nearly[x] += 1

    candidates = set(completes) | set(nearly)
    ranked = sorted(candidates, key=lambda x: (-completes[x], -nearly[x], x))
    return [{'ingredient': x, 'completes': completes[x], 'nearly': nearly[x], 'unlocked': unlocked[x]}
            for x in ranked[:top_n]]


def shopping_list(recipes, pantry, use_subs=True, k=3):
    """Greedy: buy the best ingredient, add it to the pantry, repeat k times"""
    pantry = set(pantry)
    steps = []
    for step in range(1, k + 1):
        best = best_next_ingredients(recipes, pantry, use_subs, top_n=1)
        if not best:
            break
        best = best[0]
        pantry.add(best['ingredient'])
        best['step'] = step
        best['cookable_total'] = count_cookable(recipes, pantry, use_subs)
        steps.append(best)
    return steps


if __name__ == '__main__':
    pantry = sys.argv[1:] or ['egg', 'flour', 'milk']
    driver = get_driver()
    recipes = load_recipes(driver)
    driver.close()

    print(f"Pantry: {', '.join(pantry)} (+ staples), importance >= {DEFAULT_IMPORTANCE}, substitutes on")
    print(f"Can cook now: {count_cookable(recipes, pantry)} recipes\n")

    print("Recipes you can cook or almost cook:")
    for row in rank_recipes(recipes, pantry)[:15]:
        extra = f"  swaps: {', '.join(row['swaps'])}" if row['swaps'] else ""
        print(f"  {row['recipe']:<40} missing: {', '.join(row['missing']) or '-'}{extra}")

    print("\nBest next ingredients:")
    for row in best_next_ingredients(recipes, pantry):
        print(f"  {row['ingredient']:<20} completes {row['completes']}, nearly {row['nearly']}  {row['unlocked'][:4]}")

    print("\nShopping list:")
    for row in shopping_list(recipes, pantry):
        print(f"  {row['step']}. {row['ingredient']:<20} +{row['completes']} recipes, {row['cookable_total']} cookable in total")
