"""Task A: "What can I cook, and what should I buy next?"

1. load_recipes          -> one Cypher query: every recipe with its ingredients and their substitutes
2. rank_recipes          -> recipes you can cook or almost cook with your pantry
3. best_next_ingredients -> the ingredients that complete the most recipes if you buy them
4. shopping_list         -> greedy: buy the best one, add it to the pantry, repeat
5. meal_plan             -> 5 different main dishes for the week, starting from what you have

Rules:
  - Staples (salt, black pepper, oil, water, ice) are always assumed to be in the pantry.
  - An ingredient is required if its importance is >= min_importance (see STRICTNESS).
    A recipe is cookable when no required ingredient is missing.
  - With substitutes on, a missing ingredient is covered if the pantry has a substitute
    with score >= MIN_SUB_SCORE ("lard instead of butter").
  - The match of a recipe is weighted by importance: missing the chicken costs more than missing the garnish.
  - An ingredient to buy is ranked by the value of the recipes it unlocks, not by how many (see recipe_value).

Taste: recipes close to the ones you like are worth more. Closeness comes from node2vec vectors of the recipe
graph (database/embeddings.py), stored in data/node2vec_vectors.csv so the app does not train them on start-up.
benchmarks/ compares node2vec with PageRank and TF-IDF. Substitutes use the Gemini score only.

Usage: python database/recommend.py egg flour milk
       python database/recommend.py --train-node2vec    # after the recipes change: train and store the vectors again
"""
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from dotenv import load_dotenv
from neo4j import GraphDatabase

try:
    from . import embeddings as n2v          # imported as database.recommend (app.py)
except ImportError:
    import embeddings as n2v                 # run as a script

# Importance comes from the enrichment prompt: ~1 essential, ~0.7 important, ~0.4 supporting, ~0.1 optional
STRICTNESS = {
    "Every ingredient": 0.0,
    "Skip optional extras": 0.4,
    "Main ingredients only": 0.6,
}
DEFAULT_IMPORTANCE = 0.4
MIN_SUB_SCORE = 0.7
FULL_RECIPE_SIZE = 5    # recipes with fewer ingredients than this are worth less when unlocked
TASTE_WEIGHT = 2        # a recipe very close to the ones you like is worth up to 1 + TASTE_WEIGHT times more
MAIN_TYPES = {'Meat', 'Seafood', 'Plant-Based', 'Mains / Starches'}    # macro categories used by the meal plan
NOT_MAIN_WORDS = (
    "cake", "pudding", "cookie", "pie", "tart", "brownie",
    "dessert", "sweet", "dulce", "pancake", "waffle", "muffin","breakfast"
) # Elements such as Vegan Pie were considered as vegans instead of desserts therefore being recommended.
VARIETY_PENALTY = 0.5   # how much the meal plan avoids a dish similar to one already planned
NEARLY_CREDIT = 0.1     # share of a recipe's value for taking it from 2 missing ingredients to 1
STAPLES = {'salt', 'black pepper', 'oil', 'water', 'ice'}
# Trained node2vec vectors (committed, so the app never trains on start-up)
N2V_FILE = Path(__file__).resolve().parent.parent / 'data' / 'node2vec_vectors.csv'


def get_driver():
    """Loads Neo4j database"""
    load_dotenv()
    return GraphDatabase.driver(os.environ['NEO4J_URI'],
                                auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']))

def run(driver, query, **params):
    """Runs a Cypher query and returns the rows as a list of dicts"""
    records, _, _ = driver.execute_query(query, **params)
    return [record.data() for record in records]

def list_ingredients(driver):
    """Returns all ingredients where is_staple is false"""
    rows = run(driver, "MATCH (i:Ingredient {is_staple: false}) RETURN i.name AS name ORDER BY name")
    return [row['name'] for row in rows]

def load_recipes(driver):
    """
    Loads every recipe with all its non-staple ingredients in one single query. 
    Each ingredient has its importance, whether it is
    required (importance >= min_importance) and its substitutes, best first.
    Recipes without any required ingredient are dropped.
    """
    recipes = run(driver, '''
        MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
        OPTIONAL MATCH (i)-[s:CAN_SUBSTITUTE]->(sub:Ingredient)
        WHERE s.score >= $min_score
        WITH r, i, c, sub, s ORDER BY s.score DESC
        WITH r, i, c,
             [x IN collect(CASE WHEN sub IS NULL THEN NULL
                                ELSE {name: sub.name, score: s.score} END)
              WHERE x IS NOT NULL] AS subs
        OPTIONAL MATCH (r)-[:IN_CATEGORY]->(cat:Category)
        OPTIONAL MATCH (cat)-[:PART_OF]->(m:MacroCategory)
        OPTIONAL MATCH (r)-[:FROM_AREA]->(area:Area)
        RETURN r.recipe_id AS recipe_id,
               r.name AS recipe,
               cat.name AS category,
               m.name AS macro_category,
               area.name AS area,
               collect({name: i.name, importance: c.importance, subs: subs}) AS ingredients
        ORDER BY recipe
    ''', min_score=MIN_SUB_SCORE)

    return recipes 

def with_strictness(recipes, min_importance=DEFAULT_IMPORTANCE):
    """Marks each ingredient required or not, and drops recipes with nothing required."""
    for r in recipes:
        for i in r['ingredients']:
            i['required'] = i['importance'] >= min_importance
    return [r for r in recipes if any(i['required'] for i in r['ingredients'])]


def recipe_details(driver, recipe_id):
    """All ingredients of one recipe (staples included) with amounts, plus its instructions"""
    # Obtains all ingredients for that recipe ID, with their quantity and unit
    ingredients = run(driver, '''
        MATCH (r:Recipe {recipe_id: $recipe_id})-[c:CONTAINS]->(i:Ingredient)
        RETURN i.name AS ingredient, c.quantity AS quantity, c.unit AS unit,
               c.importance AS importance, i.is_staple AS is_staple
        ORDER BY importance DESC, ingredient
    ''', recipe_id=recipe_id)
    # Obtains recipe metadata, done separataly so each ingredient does not repeat this information
    info = run(driver, '''
        MATCH (r:Recipe {recipe_id: $recipe_id})
        OPTIONAL MATCH (r)-[:IN_CATEGORY]->(c:Category)
        OPTIONAL MATCH (r)-[:FROM_AREA]->(a:Area)
        RETURN r.name AS name, r.instructions AS instructions, r.source_url AS source_url,
               c.name AS category, a.name AS area
    ''', recipe_id=recipe_id)[0]
    return info, ingredients

# Recipe graph in NetworkX, used for taste (node2vec) and for the variety of the meal plan (Adamic-Adar)
def build_graph(recipes):
    """Recipes linked to their ingredients (weight = importance), their category (0.7) and their area (0.8)"""
    G = nx.Graph()
    for r in recipes:
        r_node = ("R", r["recipe_id"])
        G.add_node(r_node)

        if r.get("category"):
            G.add_edge(r_node, ("C", r["category"]), weight=0.7)

        # Unknown areas are not stored
        if r.get("area"):
            G.add_edge(r_node, ("A", r["area"]), weight=0.8)

        for ing in r["ingredients"]:
            G.add_edge(r_node, ("I", ing["name"]), weight=float(ing.get("importance", DEFAULT_IMPORTANCE)))
    return G


def build_graph_context(recipes):
    """The recipe graph and its node2vec vectors. The vectors are read from N2V_FILE; they are only trained
    (about a minute) when the file is missing or was made for other recipes."""
    G = build_graph(recipes)
    vectors = n2v.load_vectors(G, N2V_FILE)
    if vectors is None:
        vectors = n2v.train_node2vec(G)
        n2v.save_vectors(vectors, G, N2V_FILE)
    return {"graph": G, "vectors": vectors}


def node2vec_closeness(vectors, liked_ids):
    """Cosine between every recipe and the average vector of the liked recipes, as {recipe_id: closeness}"""
    average = np.mean([vectors[("R", i)] for i in liked_ids], axis=0)
    average = average / np.linalg.norm(average)
    return {node[1]: float(vector @ average) for node, vector in vectors.items() if node[0] == "R"}


def taste_scores(context, liked_ids):
    """
    How close every recipe is to the recipes you like, from 0 to 1.
    Recipes are ranked by node2vec closeness and scored by their position (closest = 1),
    so the scores are spread evenly between 0 and 1. The liked recipes get 1.
    """
    liked = {i for i in liked_ids if ("R", i) in context["vectors"]}
    if not liked:
        return {}
    closeness = node2vec_closeness(context["vectors"], liked)
    others = sorted((i for i in closeness if i not in liked), key=closeness.get)
    scores = {recipe_id: position / len(others) for position, recipe_id in enumerate(others, start=1)}
    return scores | dict.fromkeys(liked, 1.0)


def recipe_value(recipe, taste=None):
    """
    What a recipe is worth when it gets unlocked. 1 for a normal recipe,
    less for very small ones (a 2-ingredient side), more for recipes close to the ones you like.
    """
    size = min(1, len(recipe['ingredients']) / FULL_RECIPE_SIZE)
    return size * (1 + TASTE_WEIGHT * (taste or {}).get(recipe['recipe_id'], 0))

def check_recipe(recipe, pantry, use_subs=True):
    """
    Splits the recipe's ingredients into have / swaps (covered by a substitute) / missing, and scores the match.
    match = sum(importance x cover) / sum(importance), with cover = 1 if you have the ingredient,
    the substitute's score if you swap it, 0 otherwise. Only required ingredients go into missing.

    use_subs (bool): Whether substitutes are allowed or not. The best substitute in the pantry is used.
    """
    have, swaps, missing = [], [], []
    covered = total = 0

    # Iterating through the ingredients
    for ingredient in recipe['ingredients']:
        name, importance = ingredient['name'], ingredient['importance']
        total += importance

        if name in pantry:
            have.append(name)
            covered += importance
            continue

        # Iterating through the substitutions
        subs = []
        if use_subs:
            subs = [s for s in ingredient['subs'] if s['name'] in pantry]   # best first

        # Including the possible substitution
        if subs:
            swaps.append(
                f"{subs[0]['name']} instead of {name} ({subs[0]['score']:.2f})"
            )
            covered += importance * subs[0]['score']
        elif ingredient['required']:
            missing.append(name)

    return have, swaps, missing, covered / total

def count_cookable(recipes, pantry, use_subs=True):
    """
    Obtains how many of the recipes are cookable with the current pantry
    """
    pantry = set(pantry) | STAPLES
    return sum(1 for recipe in recipes if not check_recipe(recipe, pantry, use_subs)[2])

def score_recipe(recipe, pantry, use_subs=True, taste=None):
    """Evaluates a single recipe against a pantry and returns a ranking row."""
    pantry_set = set(pantry) | STAPLES
    have, swaps, missing, match = check_recipe(recipe, pantry_set, use_subs)

    return {
        'recipe_id': recipe['recipe_id'],
        'recipe': recipe['recipe'],
        'type': recipe['macro_category'],
        'area': recipe['area'],
        'can_skip': len(recipe['ingredients']) - len(have) - len(swaps) - len(missing),  # optional, not in pantry
        'match': match,
        'plain_match': (len(have) + len(swaps)) / len(recipe['ingredients']),   # every ingredient counts 1
        'taste': (taste or {}).get(recipe['recipe_id'], 0),
        'have': have,
        'swaps': swaps,
        'missing': missing,
    }


def rank_recipes(recipes, pantry, use_subs=True, max_missing=2, taste=None):
    """
    Recipes where you have something and miss at most max_missing.
    Fewest missing first, then the weighted match (raised for recipes close to the ones you like).
    """
    pantry_set = set(pantry) | STAPLES
    # Each of the recipes are ranked with the above defined score recipe
    rows = [
      row
      for r in recipes
      if (row := score_recipe(r, pantry_set, use_subs, taste))
      and (row["have"] or row["swaps"])
      and len(row["missing"]) <= max_missing
    ]

    # Sort each of the recipes based on three steps. Each of the steps is applied only in case of a tie.
    # 1 -> Number of missing ingredients
    # 2 -> Match score and whether we like the recipe/ingredient
    # 3 -> Alphabetical match for the recipe
    return sorted(
      rows,
      key=lambda r: (
          len(r["missing"]),
          -r["match"] * (1 + TASTE_WEIGHT * r["taste"]),
          r["recipe"],
      ),
  )

def best_next_ingredients(recipes, pantry, use_subs=True, top_n=5, taste=None):
    """Ranks every ingredient you could buy by the value of the recipes it unlocks.

    An ingredient completes a recipe if it covers all its missing ingredients, directly or as a substitute
    ('completes' is the exact count). Its value adds up, over those recipes:
      - recipe_value: small recipes count less, recipes close to your likes count more
      - x the substitute's score when it completes the recipe as a substitute (sugar beats honey-for-sugar)
      - / k for the k-th recipe of the same category (the 4th dessert adds less than the 1st)
    plus NEARLY_CREDIT of the value of every recipe it takes from 2 missing ingredients to 1 ('nearly').
    """
    pantry = set(pantry) | STAPLES
    completes, nearly, partial = Counter(), Counter(), Counter()
    unlocked = defaultdict(list)    # ingredient -> [(value, category, recipe)]

    for recipe in recipes:
        missing = check_recipe(recipe, pantry, use_subs)[2]
        if not missing: # recipes we can already cook
            continue
        value = recipe_value(recipe, taste)
        subs = {i['name']: i['subs'] for i in recipe['ingredients']}
        # what you could buy to cover each missing ingredient: itself (1) or one of its substitutes (its score)
        options = []
        for m in missing:
            option = {m: 1.0}
            if use_subs:
                option |= {s['name']: s['score'] for s in subs[m]}
            options.append(option)

        # Finds any single ingredient that covers missing items at once (missing ingredient is 1 in thsi case)
        buy_all = set.intersection(*map(set, options))

        # Buying the exact ingredient will have a higher value than a proposed substitute
        for x in buy_all - pantry:
            completes[x] += 1
            unlocked[x].append((value * min(option[x] for option in options), recipe['category'], recipe['recipe']))
        if len(missing) == 2:
            for x in set.union(*map(set, options)) - buy_all - pantry:
                nearly[x] += 1
                partial[x] += NEARLY_CREDIT * value

    # Iterating through every candidate ingredient that completed or almost did, at least for one recipe
    rows = []
    for x in set(completes) | set(nearly):
        best_first = sorted(unlocked[x], key=lambda u: -u[0])
        value, seen = partial[x], Counter()
        # Applies diminishing returns on category
        # If for example one ingredient unlocks many desserts, this is not as useful.
        for unlocked_value, category, _ in best_first:
            seen[category] += 1
            value += unlocked_value / seen[category] 
        rows.append({'ingredient': x, 'value': round(value, 2), 'completes': completes[x], 'nearly': nearly[x],
                     'unlocked': [recipe for _, _, recipe in best_first]})
        
    # Sorts by highest total value, then completes, then alphabetically
    rows.sort(key=lambda row: (-row['value'], -row['completes'], row['ingredient']))
    return rows[:top_n]


def shopping_list(recipes, pantry, use_subs=True, k=3, taste=None):
    """
    Greedy: buy the most valuable ingredient, add it to the pantry. Provides a k-item shopping list.
    If an item is included in a step, it simulates buying it (includes it in the pantry), as maybe new ingredients could see 
    an increase in how relevant they are.
    """
    pantry = set(pantry)
    steps = []
    for step in range(1, k + 1):
        best = best_next_ingredients(recipes, pantry, use_subs, top_n=1, taste=taste)
        if not best:
            break
        best = best[0]
        pantry.add(best['ingredient'])
        best['step'] = step
        best['cookable_total'] = count_cookable(recipes, pantry, use_subs)
        steps.append(best)
    return steps


def similarity(G, a, b):
    """
    How alike two recipes are, from 0 to 1: half shared ingredients
    Uses Adamic-Adar on the recipe graph, normalized so identical dishes score 1.
    """
    na, nb = ('R', a['recipe_id']), ('R', b['recipe_id'])
    # Applies adamic adar
    (_, _, shared), = nx.adamic_adar_index(G, [(na, nb)])
    own = lambda node: sum(1 / math.log(G.degree(n)) for n in G[node] if G.degree(n) > 1)
    norm = math.sqrt(own(na) * own(nb))
    return shared / norm if norm else 0.0


def meal_plan(recipes, pantry, G, use_subs=True, max_missing=2, taste=None, days=5):
    """
    One main dish per day. G is the recipe graph (build_graph), used for the similarity between dishes. Greedy with variety (maximal marginal relevance): each day takes the dish with the best
    score = match x (1 + TASTE_WEIGHT x taste) - VARIETY_PENALTY x similarity to the closest dish already planned
    What you buy for one day stays in the pantry, so later days prefer dishes that reuse the same shopping.
    """
    
    # Filtering for main dishes to propose in the meal plan
    mains = {
        r['recipe_id']: r for r in recipes
        if r['macro_category'] in MAIN_TYPES
        and r.get('category') != 'Dessert'
        and not any(word in r['recipe'].lower() for word in NOT_MAIN_WORDS)
    }
    pantry, planned, plan = set(pantry), [], []
    bought_on = {}   # ingredient -> the day it is bought for

    # Iterating through each of the weekdays
    for day in range(1, days + 1):
        # Ranks recipes
        rows = rank_recipes(mains.values(), pantry, use_subs, max_missing, taste)
        if not rows:
            break
        # Orders by score
        for row in rows:
            closest = max((similarity(G, mains[row['recipe_id']], other) for other in planned), default=0)
            row['score'] = row['match'] * (1 + TASTE_WEIGHT * row['taste']) - VARIETY_PENALTY * closest

        # Takes this new meal to provide variety with respect to a different recipe
        best = max(rows, key=lambda row: row['score'])
        best['day'] = day
        used = best['have'] + [swap.split(' instead of ')[0] for swap in best['swaps']]
        best['bought_earlier'] = {name: bought_on[name] for name in used if name in bought_on}
        bought_on.update({name: day for name in best['missing']})
        plan.append(best)
        planned.append(mains.pop(best['recipe_id']))
        pantry |= set(best['missing'])
    return plan


if __name__ == '__main__':
    args = sys.argv[1:]
    driver = get_driver()
    all_recipes = load_recipes(driver)
    driver.close()

    if '--train-node2vec' in args:
        # Only needed when the recipes change. Commit the new file so nobody trains on start-up
        G = build_graph(all_recipes)
        n2v.save_vectors(n2v.train_node2vec(G), G, N2V_FILE)
        print(f"node2vec vectors saved in {N2V_FILE}")
        sys.exit()

    pantry = args or ['egg', 'flour', 'milk']
    recipes = with_strictness(all_recipes, DEFAULT_IMPORTANCE)
    G = build_graph(all_recipes)

    print(f"Pantry: {', '.join(pantry)} (+ staples), importance >= {DEFAULT_IMPORTANCE}, substitutes on")
    print(f"Can cook now: {count_cookable(recipes, pantry)} recipes\n")

    print("Recipes you can cook or almost cook:")
    for row in rank_recipes(recipes, pantry)[:15]:
        extra = f"  swaps: {', '.join(row['swaps'])}" if row['swaps'] else ""
        print(f"  {row['recipe']:<40} {row['match']:.0%}  missing: {', '.join(row['missing']) or '-'}{extra}")

    print("\nBest next ingredients:")
    for row in best_next_ingredients(recipes, pantry):
        print(f"  {row['ingredient']:<20} value {row['value']:<5} completes {row['completes']}, "
              f"nearly {row['nearly']}  {row['unlocked'][:4]}")

    print("\nShopping list:")
    for row in shopping_list(recipes, pantry):
        print(f"  {row['step']}. {row['ingredient']:<20} +{row['completes']} recipes, {row['cookable_total']} cookable in total")

    print("\nMeal plan:")
    for row in meal_plan(recipes, pantry, G):
        print(f"  Day {row['day']}: {row['recipe']:<40} {row['match']:.0%}  buy: {', '.join(row['missing']) or '-'}")
