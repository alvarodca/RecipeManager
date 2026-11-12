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

import networkx as nx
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

# Building NetworkX Graph Layer, Neo4J does not incorporate methods such as Louvain or PageRank
def build_graph_context(recipes, seed=42):
    """
    Builds a NetworkX graph of Recipes, Ingredients, Categories and Areas.
    Uses Louvain community detection for an initial partitition into culinary clusters.
    """
    G = nx.Graph()

    # Storing the recipes
    for r in recipes:
        r_node = ("R", r["recipe_id"])
        G.add_node(r_node, kind="recipe", name=r["recipe"])

        # Category
        if r.get("category"):
            c_node = ("C", r["category"])
            G.add_node(c_node, kind="category")
            G.add_edge(r_node, c_node, weight=0.7)

        # Area, no unknown values are stored
        if r.get("area"):
            a_node = ("A", r["area"])
            G.add_node(a_node, kind="area")
            G.add_edge(r_node, a_node, weight = 0.8)

        for ing in r["ingredients"]:
            i_node = ("I", ing["name"])
            G.add_node(i_node, kind="ingredient")
            G.add_edge(r_node, i_node, weight=float(ing.get("importance", DEFAULT_IMPORTANCE)))

    # Louvain communities, no predefined k
    node_to_comm = {}
    communities = []
    if G.number_of_nodes() > 0:
        communities = nx.community.louvain_communities(
            G, weight ="weight", resolution =1.1, seed=seed # resolution higher than 1 favors smaller clusters
        )
        # Assigining each of the nodes to a specific community
        for comm_id, members in enumerate(communities):
            for node in members:
                node_to_comm[node] = comm_id

    return {
        "graph": G,
        "node_to_comm":node_to_comm,
        "communities": communities,
        "ppr": {}
    }

# Following code computes Personalized Page Rank at a specific recipe node
def recipe_ppr(context, recipe_id, alpha = 0.85):
    """
    Computes personalized page rank, additionally, if it is already computed it caches it
    The main difference between personalized page rank and page rank is that page rank is node independent,
    however, here we personalize it by setting preference nodes which work as our initial nodes, which allows
    for obtaining their page rank values. Additionally, it always resets to the initial recipe,
    therefore the main ingredients of that recipe obtain an elevated probability mass.
    """
    cache = context["ppr"]
    if recipe_id in cache:
        return cache[recipe_id]

    # Initializing the graph to compute personalized page rank
    G = context["graph"]
    r_node = ("R", recipe_id)
    if r_node not in G:
        cache[recipe_id] = {}
        return cache[recipe_id]

    scores = nx.pagerank(G, alpha=alpha, personalization={r_node: 1.0}, weight="weight")
    cache[recipe_id] = scores
    return scores 

def rank_substitutes(context, recipe_id, candidate_subs):
    """
    Provides a composite rank for each of the substitutes.
    This combines the provided score by the Gemini API with the additional scores provided by
    both PageRank and Louvain which provide context into our actual app. (Context - aware)
    """

    # If no possible substitutes are passed, returns an empty list
    if not candidate_subs:
        return []

    # Obtaining personalized page rank
    ppr = recipe_ppr(context, recipe_id)

    # Obtains the page rank per substitute ingredient
    raw_ppr = [ppr.get(('I', s['name']), 0.0) for s in candidate_subs]

    # Computes max value for normalization
    max_ppr = max(raw_ppr) if raw_ppr else 0.0

    # Extracts the community obtained by Louvain
    node_to_comm = context["node_to_comm"]
    r_comm = node_to_comm.get(("R", recipe_id))
    

    # Assigining the score
    scored = []

    # Iterating through the ingredient substitutes as well as the page rank method
    for sub, ppr_val in zip(candidate_subs, raw_ppr):
        # Staples are not provided, default value
        if ('I', sub['name']) not in context['graph']:
            context_fit = 0.5
            same_cluster = False
        else:
            # Normalizes page rank. Closest candidate get a value of 1, just in case, if all values are 0, defaults to 0.5
            ppr_fit = (ppr_val / max_ppr) if max_ppr > 0 else 0.5

            # Checks if the louvain community is in the same culinary cluster as the recipe
            s_comm = node_to_comm.get(('I', sub['name']))
            same_cluster = (r_comm is not None and r_comm == s_comm)

            # Context Score (0.65 for PR and 0.35 for Louvain communities)
            context_fit = 0.65 * ppr_fit + 0.35 * (1.0 if same_cluster else 0.0)

        # Final score will have 80 from LLM and 20 from context
        final_score = round(sub['score'] * (0.80 + 0.20 * context_fit), 3)

        scored.append({
            'name': sub['name'],
            'base_score': sub['score'],
            'final_score': final_score,
            'same_cluster': same_cluster,
        })

    return sorted(scored, key=lambda x: (-x['final_score'], -x['base_score'], x['name']))


def with_staples(pantry):
    """Staples are always available, also as substitutes (oil instead of butter)"""
    return set(pantry) | STAPLES


def check_recipe(recipe, pantry, use_subs=True, sub_context=None):
    """
    Splits the recipe's ingredients into have / swaps (covered by a substitute) / missing
    sub_context provides PageRank and Louvain scores (Context Aware) for ranking the possible ingredients
    """
    have, swaps, missing = [], [], []

    # Iteraring through the ingredients
    for ingredient in recipe['ingredients']:
        name = ingredient['name']
        
        # If we already own the ingredient, stored into have
        if name in pantry:
            have.append(name)

        # If we do not have the ingredient, we check whether its valid substitutes are in our pantry.
        elif use_subs and ingredient["subs"]:
            # Ranking the possible substitutes by what we already have
            ranked = rank_substitutes(sub_context, recipe["recipe_id"], ingredient["subs"]) if sub_context else ingredient["subs"]
            
            # Returns the highest scoring ranked substitute
            best = next((s for s in ranked if s["name"] in pantry), None)
            if best:
                score = best['final_score'] if 'final_score' in best else best['score']
                swaps.append(f"{best['name']} instead of {name} ({score:.2f})")
            else:
                missing.append(name)
        else:
            missing.append(name)
    return have, swaps, missing


def count_cookable(recipes, pantry, use_subs=True):
    pantry = with_staples(pantry)
    return sum(1 for recipe in recipes if not check_recipe(recipe, pantry, use_subs)[2])


def rank_recipes(recipes, pantry, use_subs=True, max_missing=2, sub_context = None):
    """Recipes where you have something and miss at most max_missing, fewest missing first"""
    pantry = with_staples(pantry)
    rows = []
    for recipe in recipes:
        have, swaps, missing = check_recipe(recipe, pantry, use_subs, sub_context= sub_context)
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


def best_next_ingredients(recipes, pantry, use_subs=True, top_n=5, sub_context = None):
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
        ing_map = {i['name']: i['subs'] for i in recipe['ingredients']}
        options = []
        for m in missing:
            opts = {m: 1.0}
            if use_subs and ing_map[m]:
                ranked = rank_substitutes(sub_context, recipe['recipe_id'], ing_map[m]) if sub_context else ing_map[m]
                for s in ranked:
                    opts[s['name']] = s['final_score'] if 'final_score' in s else s['score']
            options.append(opts)

        # what you could buy to cover each missing ingredient: itself or one of its substitutes
        opt_sets = [set(o) for o in options]

        for x in set.intersection(*opt_sets) - pantry:
            completes[x] += 1
            unlocked[x].append(recipe['recipe'])
        if len(missing) == 2:
            for x in set.union(*opt_sets) - set.intersection(*opt_sets) - pantry:
                nearly[x] += 1

    candidates = set(completes) | set(nearly)
    ranked = sorted(candidates, key=lambda x: (-completes[x], -nearly[x], x))
    return [{'ingredient': x, 'completes': completes[x], 'nearly': nearly[x], 'unlocked': unlocked[x]}
            for x in ranked[:top_n]]


def shopping_list(recipes, pantry, use_subs=True, k=3, sub_context = None):
    """Greedy: buy the best ingredient, add it to the pantry, repeat k times"""
    pantry = set(pantry)
    steps = []
    for step in range(1, k + 1):
        best = best_next_ingredients(recipes, pantry, use_subs, top_n=1, sub_context= sub_context)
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
    sub_context = build_graph_context(recipes)

    print(f"Pantry: {', '.join(pantry)} (+ staples), importance >= {DEFAULT_IMPORTANCE}, substitutes on")
    print(f"Can cook now: {count_cookable(recipes, pantry)} recipes\n")

    print("Recipes you can cook or almost cook:")
    for row in rank_recipes(recipes, pantry, sub_context=sub_context)[:15]:
        extra = f"  swaps: {', '.join(row['swaps'])}" if row['swaps'] else ""
        print(f"  {row['recipe']:<40} missing: {', '.join(row['missing']) or '-'}{extra}")

    print("\nBest next ingredients:")
    for row in best_next_ingredients(recipes, pantry, sub_context=sub_context):
        print(f"  {row['ingredient']:<20} completes {row['completes']}, nearly {row['nearly']}  {row['unlocked'][:4]}")

    print("\nShopping list:")
    for row in shopping_list(recipes, pantry, sub_context=sub_context):
        print(f"  {row['step']}. {row['ingredient']:<20} +{row['completes']} recipes, {row['cookable_total']} cookable in total")
