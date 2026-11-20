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

Graph method: node2vec (database/embeddings.py), used for taste only (closeness to the liked recipes).
  - The vectors are read from data/node2vec/*.csv (committed), so the app never trains on start-up.
  - Substitutes are scored by Gemini alone (SUBSTITUTE_CONTEXT = False): the benchmark found the graph part
    of the substitute score did no better.
  - Personalized PageRank + Louvain ('ppr') was the previous method. Its code is kept below but disabled
    (PPR_ENABLED = False); the benchmarks turn it on to compare the two.
  Everything else (cookable, best ingredient, shopping list) is exact set logic and does not change.

Usage: python database/recommend.py egg flour milk
       python database/recommend.py --warm-cache     # train node2vec and store the vectors (only after a data change)
"""
import os
import sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import scipy.sparse as sp
import networkx as nx
from dotenv import load_dotenv
from neo4j import GraphDatabase

try:
    from . import embeddings as n2v          # imported as database.recommend (app.py)
except ImportError:
    import embeddings as n2v                 # run as a script, or with database/ on sys.path (benchmarks)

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
VARIETY_PENALTY = 0.5   # how much the meal plan avoids a dish similar to one already planned
NEARLY_CREDIT = 0.1     # share of a recipe's value for taking it from 2 missing ingredients to 1
STAPLES = {'salt', 'black pepper', 'oil', 'water', 'ice'}
GRAPH_METHODS = ('ppr', 'node2vec')
GRAPH_METHOD = 'node2vec'   # the graph method of the app (taste)
# Personalized PageRank + Louvain (method='ppr'): disabled, node2vec replaced it. The code is kept for reference
# and for the benchmarks, which set this to True to compare both methods.
PPR_ENABLED = False
# Graph part of the substitute score (PageRank + Louvain, or node2vec + k-means; see rank_substitutes).
# Off: a substitute is scored by Gemini alone. The benchmark found it changed under 1% of the swaps users see.
SUBSTITUTE_CONTEXT = False
# Trained node2vec vectors, one CSV per graph (committed, so the app never trains on start-up)
N2V_CACHE_DIR = Path(__file__).resolve().parent.parent / 'data' / 'node2vec'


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

def load_recipes(driver, min_importance=DEFAULT_IMPORTANCE):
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

    # Flag an ingredient with required if its value is higher than the minimum importance
    for recipe in recipes:
        for ingredient in recipe['ingredients']:
            ingredient['required'] = ingredient['importance'] >= min_importance

    # Drops any recipe with zero required ingredients
    return [recipe for recipe in recipes if any(i['required'] for i in recipe['ingredients'])]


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

# Building NetworkX Graph Layer, Neo4J does not incorporate methods such as Louvain or PageRank
def build_graph_context(recipes, seed=42, method=GRAPH_METHOD, n2v_params=None, cache_dir=None):
    """
    Builds a NetworkX graph of Recipes, Ingredients, Categories and Areas.
    Uses Louvain community detection for an initial partitition into culinary clusters.

    method = 'node2vec' (default): node2vec vectors of the graph (add_node2vec), n2v_params overrides
    embeddings.N2V_DEFAULTS. cache_dir: read the stored vectors from there, or train and store them.
    method = 'ppr' (disabled, needs PPR_ENABLED): Personalized PageRank instead, the previous method.
    taste_scores, rank_substitutes and similar_recipes read context['method'].
    The Louvain communities are always computed: their number sets the number of node2vec k-means clusters.
    """
    _check_method(method)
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
    if G.number_of_nodes() > 0:
        communities = nx.community.louvain_communities(
            G, weight ="weight", resolution =1.1, seed=seed # resolution higher than 1 favors smaller clusters
        )
        # Assigining each of the nodes to a specific community
        node_to_comm = {
        node: cid for cid, members in enumerate(communities) for node in members
        }

    context = {
    "graph": G,
    "node_to_comm": node_to_comm,
    "ppr": {},
    "method": method,
    }
    if method == 'ppr':
        if SUBSTITUTE_CONTEXT:          # only the substitute score reads the per-recipe PageRank
            precompute_ppr(context)
    else:
        add_node2vec(context, seed=seed, cache_dir=cache_dir, **(n2v_params or {}))
    return context

def add_node2vec(context, seed=42, n_clusters=None, cache_dir=None, **params):
    """Trains node2vec on context['graph'] and adds to the context:
      n2v          the embeddings (embeddings.train_node2vec)
      n2v_comm     k-means clusters over the vectors, as many as Louvain found unless n_clusters is given
      n2v_recipe   per recipe: importance-weighted sum of its ingredient vectors and the total weight,
                   so rank_substitutes can leave the missing ingredient out in O(1)
    With cache_dir, the vectors and clusters are read from a CSV there when this exact graph, settings and seed
    were trained before (no training, no gensim or scikit-learn), otherwise trained and written there.
    Write them ahead of time with: python database/recommend.py --warm-cache
    Does not change context['method']: use with_method to switch. Returns the context."""
    G = context['graph']
    k = n_clusters or max(2, len(set(context['node_to_comm'].values())))    # as many clusters as Louvain
    emb, comm = n2v.load_cached(cache_dir, G, seed, params, k) if cache_dir else (None, None)
    if emb is None:
        emb = n2v.train_node2vec(G, seed=seed, **params)
        comm = n2v.embedding_communities(emb, k, seed)
        if cache_dir:
            n2v.save_cached(cache_dir, G, seed, params, k, emb, comm)
    context['n2v'] = emb
    context['n2v_comm'] = comm
    recipe_sum = {}
    for node in G:
        if node[0] == 'R':
            ings = [(m, G[node][m]['weight']) for m in G[node] if m[0] == 'I']
            vec = sum((w * emb['vectors'][emb['index'][m]] for m, w in ings), np.zeros(emb['vectors'].shape[1]))
            recipe_sum[node[1]] = (vec, sum(w for _, w in ings))
    context['n2v_recipe'] = recipe_sum
    context['n2v_cache'] = {}
    return context


def _check_method(method):
    if method not in GRAPH_METHODS:
        raise ValueError(f"method must be one of {GRAPH_METHODS}, got {method!r}")
    if method == 'ppr' and not PPR_ENABLED:
        raise ValueError("PageRank + Louvain ('ppr') is disabled, node2vec replaced it (set PPR_ENABLED = True)")


def with_method(context, method):
    """The same context read with another graph method (shares the graph, caches and embeddings).
    'ppr' fills its PageRank cache on demand if build_graph_context did not precompute it."""
    _check_method(method)
    if method == 'node2vec' and 'n2v' not in context:
        raise ValueError("this context has no node2vec embeddings, call add_node2vec first")
    return {**context, 'method': method}


def _cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


def n2v_recipe_context(context, recipe_id, leave_out=None):
    """The 'flavour' of a recipe in embedding space: importance-weighted mean of its ingredient vectors,
    without leave_out (the ingredient being replaced). Falls back to the recipe's own vector."""
    emb = context['n2v']
    vec, total = context['n2v_recipe'].get(recipe_id, (None, 0.0))
    if vec is not None and leave_out is not None:
        G, r_node, i_node = context['graph'], ('R', recipe_id), ('I', leave_out)
        if G.has_edge(r_node, i_node) and (v := n2v.vector(emb, i_node)) is not None:
            w = G[r_node][i_node]['weight']
            vec, total = vec - w * v, total - w
    if vec is None or total <= 1e-9 or not np.any(vec):
        return n2v.vector(emb, ('R', recipe_id))
    return vec / total


def n2v_substitute_closeness(context, recipe_id, ingredient, names):
    """How well each candidate fits the recipe: max(0, cos(candidate, recipe context)).
    The node2vec counterpart of the PageRank mass the recipe sends to the candidate: rank_substitutes divides it
    by the best candidate, and unrelated (cos <= 0) or unknown candidates get 0, like an ingredient PageRank never
    reaches. Cached per (recipe, ingredient, candidates), like the PageRank cache."""
    key = (recipe_id, ingredient, tuple(names))
    cache = context.setdefault('n2v_cache', {})
    if key not in cache:
        target = n2v_recipe_context(context, recipe_id, leave_out=ingredient)
        if target is None:
            cache[key] = [0.0] * len(names)
        else:
            cos = n2v.cosine_to(context['n2v'], target, [('I', n) for n in names])
            cache[key] = [0.0 if np.isnan(c) else max(0.0, float(c)) for c in cos]
    return cache[key]


# ---------------------------------------------------------------------------------------------------
# Personalized PageRank: DISABLED (PPR_ENABLED = False). node2vec replaced it; kept for the benchmarks.
# ---------------------------------------------------------------------------------------------------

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

def precompute_ppr(context, alpha=0.85, tol=1e-6, max_iter=100):
    """
    Computes the personalized PageRank of every recipe at once and stores it in context["ppr"],
    so recipe_ppr always finds it in its cache and the first query is as fast as the rest.
    Same power iteration as nx.pagerank (same matrix, start vector, dangling rule, tolerance and
    stopping rule per recipe), but all recipes together: a dense block times a sparse matrix.
    Only ingredient nodes are kept, they are the only ones rank_substitutes looks up.
    """
    G = context["graph"]
    nodes = list(G)
    N = len(nodes)
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight="weight", dtype=float)
    S = A.sum(axis=1)
    dangling = S == 0
    P = sp.csr_array(sp.diags_array(np.divide(1.0, S, out=np.zeros(N), where=~dangling)) @ A)
    PT = P.T.tocsr()
    seeds = [k for k, n in enumerate(nodes) if n[0] == "R"]
    pers = np.zeros((len(seeds), N))
    pers[np.arange(len(seeds)), seeds] = 1.0
    X = np.full((len(seeds), N), 1.0 / N)
    active = np.ones(len(seeds), dtype=bool)     # each recipe stops when nx.pagerank would stop it
    for _ in range(max_iter):
        idx = np.nonzero(active)[0]
        Xi = X[idx]
        new = alpha * ((PT @ Xi.T).T + Xi[:, dangling].sum(axis=1, keepdims=True) * pers[idx]) \
            + (1 - alpha) * pers[idx]
        err = np.abs(new - Xi).sum(axis=1)
        X[idx] = new
        active[idx[err < N * tol]] = False
        if not active.any():
            break
    else:
        raise nx.PowerIterationFailedConvergence(max_iter)
    ingredients = [k for k, n in enumerate(nodes) if n[0] == "I"]
    for row, k in enumerate(seeds):
        context["ppr"][nodes[k][1]] = {nodes[j]: float(X[row, j]) for j in ingredients}
    return context

def rank_substitutes(context, recipe_id, candidate_subs, ingredient=None):
    """
    Provides a composite rank for each of the substitutes.
    This combines the provided score by the Gemini API with the additional scores provided by
    both PageRank and Louvain which provide context into our actual app. (Context - aware)

    With context['method'] == 'node2vec' the two graph signals come from the embeddings instead:
    closeness = max(0, cos(substitute, recipe without `ingredient`)) replaces the PageRank value and the
    k-means cluster replaces the Louvain community. Same weights and normalization as PageRank.
    `ingredient` (the one being replaced) is only used by node2vec.
    """

    # If no possible substitutes are passed, returns an empty list
    if not candidate_subs:
        return []

    if context.get('method', GRAPH_METHOD) == 'node2vec':
        raw_ppr = n2v_substitute_closeness(context, recipe_id, ingredient, [s['name'] for s in candidate_subs])
        node_to_comm = context['n2v_comm']
    else:
        # Obtaining personalized page rank
        ppr = context["ppr"].get(recipe_id, {})

        # Obtains the page rank per substitute ingredient
        raw_ppr = [ppr.get(('I', s['name']), 0.0) for s in candidate_subs]

        # Extracts the community obtained by Louvain
        node_to_comm = context["node_to_comm"]

    # Computes max value for normalization
    max_ppr = max(raw_ppr) if raw_ppr else 0.0

    r_comm = node_to_comm.get(("R", recipe_id))
    
    # Assigining the score
    scored = []

    # Iterating through the ingredient substitutes as well as the page rank method
    for sub, ppr_val in zip(candidate_subs, raw_ppr):
        i_node = ("I", sub["name"])
        # Staples are not provided, default value
        if i_node not in context['graph']:
            context_fit = 0.5
        else:
            # Normalizes page rank. Closest candidate get a value of 1, just in case, if all values are 0, defaults to 0.5
            ppr_fit = (ppr_val / max_ppr) if max_ppr > 0 else 0.5

            # Checks if the louvain community is in the same culinary cluster as the recipe
            same_cluster = r_comm is not None and r_comm == node_to_comm.get(i_node)

            # Context Score (0.65 for PR and 0.35 for Louvain communities)
            context_fit = 0.65 * ppr_fit + 0.35 * float(same_cluster)

        # Final score will have 80 from LLM and 20 from context
        final_score = round(sub['score'] * (0.80 + 0.20 * context_fit), 3)

        scored.append((-final_score, -sub["score"], sub["name"], final_score))

    return [{"name": name, "score": score} for _, _, name, score in sorted(scored)]


def taste_scores(context, liked_ids, method=None):
    """
    How close every recipe is to the recipes you like, from 0 to 1.
    Personalized PageRank that restarts at the liked recipes: the walk reaches other recipes through shared
    ingredients (weighted by importance), category and area. Recipes are then scored by their position in
    that ranking (best = 1), because the raw PageRank values are too skewed to use directly.

    node2vec (method, or context['method']): cosine between each recipe and the mean vector of the liked
    recipes, then the same position-based score, so the rest of the app reads it the same way.
    """
    graph = context['graph']
    seeds = {('R', recipe_id): 1.0 for recipe_id in liked_ids if ('R', recipe_id) in graph}
    if not seeds:
        return {}
    raw = taste_raw(context, seeds, method)
    others = sorted((node for node in graph if node[0] == 'R' and node not in seeds), key=raw.get)
    scores = {node[1]: position / len(others) for position, node in enumerate(others, start=1)}
    return scores | {node[1]: 1.0 for node in seeds}


def taste_raw(context, seeds, method=None):
    """The raw closeness to the seed recipes that taste_scores ranks by: node -> value (higher = closer).
    PageRank mass for 'ppr', cosine to the centroid of the seed vectors for 'node2vec'."""
    method = method or context.get('method', GRAPH_METHOD)
    _check_method(method)
    graph = context['graph']
    if method == 'node2vec':
        emb = context['n2v']
        centroid = np.mean([n2v.vector(emb, s) for s in seeds], axis=0)
        recipes = [node for node in graph if node[0] == 'R']
        return dict(zip(recipes, n2v.cosine_to(emb, centroid, recipes)))
    return nx.pagerank(graph, personalization=dict.fromkeys(seeds, 1.0), weight='weight')


def similar_recipes(context, recipe_id, k=5, method=None):
    """The k recipes closest to one recipe ('more like this'), as [(recipe_id, closeness)], best first.
    PageRank restarting at the recipe, or the cosine of the recipe vectors with node2vec."""
    node = ('R', recipe_id)
    if node not in context['graph']:
        return []
    raw = taste_raw(context, {node: 1.0}, method)
    ranked = sorted((n for n in raw if n[0] == 'R' and n != node), key=lambda n: (-raw[n], n[1]))
    return [(n[1], float(raw[n])) for n in ranked[:k]]


def recipe_value(recipe, taste=None):
    """
    What a recipe is worth when it gets unlocked. 1 for a normal recipe,
    less for very small ones (a 2-ingredient side), more for recipes close to the ones you like.
    """
    size = min(1, len(recipe['ingredients']) / FULL_RECIPE_SIZE)
    return size * (1 + TASTE_WEIGHT * (taste or {}).get(recipe['recipe_id'], 0))

def check_recipe(recipe, pantry, use_subs=True, sub_context=None):
    """
    Splits the recipe's ingredients into have / swaps (covered by a substitute) / missing, and scores the match.
    match = sum(importance x cover) / sum(importance), with cover = 1 if you have the ingredient,
    the substitute's score if you swap it, 0 otherwise. Only required ingredients go into missing.
    sub_context adds the PageRank and Louvain scores (context aware) to choose between substitutes.
    
    use_subs (bool): Whether substitutes are allowed or not
    sub_context : If graph context is allowed (Incorporates context with PageRank and Louvain)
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
        if use_subs and ingredient['subs']:
            # ranked over all the substitutes of the ingredient, so the scores do not depend on the pantry
            pool = (
                rank_substitutes(sub_context, recipe['recipe_id'], ingredient['subs'], name)
                if sub_context and SUBSTITUTE_CONTEXT
                else ingredient['subs']
            )
            subs = [s for s in pool if s['name'] in pantry]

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

def score_recipe(recipe, pantry, use_subs=True, sub_context=None, taste=None):
    """Evaluates a single recipe against a pantry and returns a ranking row."""
    pantry_set = set(pantry) | STAPLES
    have, swaps, missing, match = check_recipe(
        recipe, pantry_set, use_subs, sub_context
    )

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


def rank_recipes(recipes, pantry, use_subs=True, max_missing=2, sub_context=None, taste=None):
    """
    Recipes where you have something and miss at most max_missing.
    Fewest missing first, then the weighted match (raised for recipes close to the ones you like).
    """
    pantry_set = set(pantry) | STAPLES
    # Each of the recipes are ranked with the above defined score recipe
    rows = [
      row
      for r in recipes
      if (row := score_recipe(r, pantry_set, use_subs, sub_context, taste))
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

def best_next_ingredients(recipes, pantry, use_subs=True, top_n=5, taste=None, sub_context=None):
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
        # with sub_context the substitutes use their context aware score
        options = []
        for m in missing:
            option = {m: 1.0}
            if use_subs and subs[m]:
                ranked = (rank_substitutes(sub_context, recipe['recipe_id'], subs[m], m)
                          if sub_context and SUBSTITUTE_CONTEXT else subs[m])
                option |= {s['name']: s['final_score'] if 'final_score' in s else s['score'] for s in ranked}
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


def shopping_list(recipes, pantry, use_subs=True, k=3, taste=None, sub_context=None):
    """
    Greedy: buy the most valuable ingredient, add it to the pantry. Provides a k-item shopping list.
    If an item is included in a step, it simulates buying it (includes it in the pantry), as maybe new ingredients could see 
    an increase in how relevant they are.
    """
    pantry = set(pantry)
    steps = []
    for step in range(1, k + 1):
        best = best_next_ingredients(recipes, pantry, use_subs, top_n=1, taste=taste, sub_context=sub_context)
        if not best:
            break
        best = best[0]
        pantry.add(best['ingredient'])
        best['step'] = step
        best['cookable_total'] = count_cookable(recipes, pantry, use_subs)
        steps.append(best)
    return steps


def similarity(a, b, context=None):
    """
    How alike two recipes are, from 0 to 1: half shared ingredients (Jaccard), half same category.
    With a context that has node2vec embeddings: the cosine of the two recipe vectors (below 0 counts as 0).
    """
    if context is not None and 'n2v' in context:
        va, vb = (n2v.vector(context['n2v'], ('R', r['recipe_id'])) for r in (a, b))
        if va is not None and vb is not None:
            return max(0.0, float(va @ vb))
    a_names, b_names = ({i['name'] for i in recipe['ingredients']} for recipe in (a, b))
    return 0.5 * len(a_names & b_names) / len(a_names | b_names) + 0.5 * (a['category'] == b['category'])


def meal_plan(recipes, pantry, use_subs=True, max_missing=2, sub_context=None, taste=None, days=5,
              variety='jaccard'):
    """
    One main dish per day. Greedy with variety (maximal marginal relevance): each day takes the dish with the best
    score = match x (1 + TASTE_WEIGHT x taste) - VARIETY_PENALTY x similarity to the closest dish already planned
    What you buy for one day stays in the pantry, so later days prefer dishes that reuse the same shopping.
    variety = 'jaccard' (default): similarity by shared ingredients and category;
              'node2vec': cosine of the recipe vectors (needs a sub_context with embeddings).
    """
    if variety not in ('jaccard', 'node2vec'):
        raise ValueError(f"variety must be 'jaccard' or 'node2vec', got {variety!r}")
    if variety == 'node2vec' and (sub_context is None or 'n2v' not in sub_context):
        raise ValueError("variety='node2vec' needs a sub_context with node2vec embeddings")
    sim_context = sub_context if variety == 'node2vec' else None
    mains = {r['recipe_id']: r for r in recipes if r['macro_category'] in MAIN_TYPES}
    pantry, planned, plan = set(pantry), [], []
    bought_on = {}   # ingredient -> the day it is bought for
    for day in range(1, days + 1):
        rows = rank_recipes(mains.values(), pantry, use_subs, max_missing, sub_context, taste)
        if not rows:
            break
        for row in rows:
            closest = max((similarity(mains[row['recipe_id']], other, sim_context) for other in planned), default=0)
            row['score'] = row['match'] * (1 + TASTE_WEIGHT * row['taste']) - VARIETY_PENALTY * closest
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
    if '--warm-cache' in args:
        # trains node2vec for every strictness setting and stores the vectors in data/node2vec/, so the app only
        # reads them. Needed only when the recipes in Neo4j or N2V_DEFAULTS change (the file name changes then)
        import time
        driver = get_driver()
        for label, min_importance in STRICTNESS.items():
            t = time.perf_counter()
            ctx = build_graph_context(load_recipes(driver, min_importance), method='node2vec', cache_dir=N2V_CACHE_DIR)
            print(f"{label:<22} {'loaded' if ctx['n2v'].get('cached') else 'trained and saved'} "
                  f"in {time.perf_counter() - t:.1f} s")
        driver.close()
        print(f"node2vec vectors: {N2V_CACHE_DIR} (commit this folder so nobody trains on start-up)")
        sys.exit()
    method = GRAPH_METHOD
    pantry = args or ['egg', 'flour', 'milk']
    driver = get_driver()
    recipes = load_recipes(driver)
    driver.close()
    sub_context = build_graph_context(recipes, method=method, cache_dir=N2V_CACHE_DIR)

    print(f"Pantry: {', '.join(pantry)} (+ staples), importance >= {DEFAULT_IMPORTANCE}, substitutes on, "
          f"graph method {method}")
    print(f"Can cook now: {count_cookable(recipes, pantry)} recipes\n")

    print("Recipes you can cook or almost cook:")
    for row in rank_recipes(recipes, pantry, sub_context=sub_context)[:15]:
        extra = f"  swaps: {', '.join(row['swaps'])}" if row['swaps'] else ""
        print(f"  {row['recipe']:<40} {row['match']:.0%}  missing: {', '.join(row['missing']) or '-'}{extra}")

    print("\nBest next ingredients:")
    for row in best_next_ingredients(recipes, pantry, sub_context=sub_context):
        print(f"  {row['ingredient']:<20} value {row['value']:<5} completes {row['completes']}, "
              f"nearly {row['nearly']}  {row['unlocked'][:4]}")

    print("\nShopping list:")
    for row in shopping_list(recipes, pantry, sub_context=sub_context):
        print(f"  {row['step']}. {row['ingredient']:<20} +{row['completes']} recipes, {row['cookable_total']} cookable in total")

    print("\nMeal plan:")
    for row in meal_plan(recipes, pantry, sub_context=sub_context):
        print(f"  Day {row['day']}: {row['recipe']:<40} {row['match']:.0%}  buy: {', '.join(row['missing']) or '-'}")
