"""Time-complexity experiment: does using the recipe-ingredient graph structure pay off?

Nothing in the project is modified. This script imports database/recommend.py as it is and reads the
parquet files in data/ (Neo4j is only needed for the optional part 4).

Part 1  Q1-Q3 on the real data, 4 implementations that must give the same answer:
          brute     no structure: pandas, try every ingredient and re-check every recipe (like check_recommend.py)
          current   database/recommend.py as it is (one pass over all recipes)
          matrix    sparse recipe x ingredient incidence matrix (the bipartite graph written as a matrix)
          local     graph traversal: start at the pantry nodes, follow CAN_SUBSTITUTE and CONTAINS edges,
                    only touch the recipes next to the pantry
        Q1 = rank_recipes, Q2 = best_next_ingredients, Q3 = shopping_list (greedy by value, k = 3).
        No graph context here (sub_context=None, no liked recipes): this part is about the structure.
Part 2  The PageRank + Louvain context (context-aware substitutes) and its cold start, on what app2.py computes
        when a pantry is entered: best ingredients, shopping list, meal plan and recipes table.
          on demand    before the fix: empty cache, one nx.pagerank per recipe the first time it is needed
          precomputed  now: recommend.precompute_ppr fills the cache in build_graph_context, checked against networkx
          node2vec     the alternative graph method (recommend.build_graph_context(method='node2vec')), same pages
Part 3  Scaling: Part 1 on synthetic datasets with 1k to 100k recipes
Part 4  (--neo4j) Cypher: scan every recipe vs start from the pantry nodes, timed on the server
Part 5  Quality: Personalized PageRank + Louvain (current) vs node2vec embeddings + k-means, same graph
          5.1 taste       simulated users on a masked graph: 25% of the recipes per area lose their area and
                          category edges; 5 liked recipes of an area/category, rank the masked recipes
          5.2 substitutes does the graph alone find the Gemini substitutes of an ingredient? (link prediction)
          5.3 in the app  context-aware substitute choice: how often each method changes it, agreement,
                          blind A/B file of the disagreements for manual rating
          5.4 clusters    Louvain vs k-means: modularity, NMI with area and macro category
          5.5 app effect  same pantries + liked recipes: overlap of tables, best ingredient, meal plan variety
          5.6 stability   node2vec is random: agreement between training seeds
        node2vec settings: DeepWalk (p=1, q=1), q=0.5 (walks outward), q=2 (walks stay local), 3 seeds each
        no-graph baselines: random, ingredient Jaccard, ingredient TF-IDF cosine (content-based recommender),
                            co-occurrence and popularity (substitutes)
Part 6  Does the graph change what the app shows? The same pantries with the graph context off (Gemini scores only,
        no taste), substitutes only, and substitutes + taste, for PageRank and node2vec
Part 7  (opt-in, slow) node2vec hyperparameters: which settings make the vectors more stable (same answer with
        another training seed) and more accurate (the Part 5.1 taste test), and what each costs in training time

Usage (from the project root):
    python benchmarks/time_complexity.py                  # parts 1-3, 5 and 6
    python benchmarks/time_complexity.py --parts 2 5      # only some parts
    python benchmarks/time_complexity.py --quick          # small smoke test
    python benchmarks/time_complexity.py --parts 4 --neo4j
Results: benchmarks/results/*.csv and *.png (results/before_fix/ = run before the three fixes)
"""
import argparse
import contextlib
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'database'))
import recommend as R  # noqa: E402  (the project code, unchanged)
R.PPR_ENABLED = True   # PageRank + Louvain is disabled in the app (node2vec replaced it); the benchmarks compare both

DATA = ROOT / 'data'
OUT = Path(__file__).resolve().parent / 'results'
SEED = 42


# ============================================================================================
# Data: the same structure that recommend.load_recipes returns from Neo4j, built from parquet
# ============================================================================================

def load_recipes_parquet(min_importance=R.DEFAULT_IMPORTANCE):
    """Mirror of recommend.load_recipes (the Cypher query) without Neo4j, so timings don't include the network:
    every non-staple ingredient with its importance, 'required' flag and substitutes (best first)"""
    enriched = pd.read_parquet(DATA / 'datasets/recipe_ingredients_enriched.parquet')
    meta = pd.read_parquet(DATA / 'datasets/recipes_canonical.parquet').set_index('recipe_id')
    subs = pd.read_parquet(DATA / 'datasets/ingredient_substitutes.parquet')
    subs = subs[subs['score'] >= R.MIN_SUB_SCORE].sort_values(['ingredient', 'score'], ascending=[True, False],
                                                              kind='stable')
    subs_of = {i: [{'name': s, 'score': float(sc)} for s, sc in zip(g['substitute'], g['score'])]
               for i, g in subs.groupby('ingredient')}
    rows = enriched[~enriched['ingredient'].isin(R.STAPLES)]

    recipes = []
    for rid, g in rows.groupby('recipe_id'):
        m = meta.loc[rid]
        ingredients = [{'name': n, 'importance': float(imp), 'subs': subs_of.get(n, []),
                        'required': float(imp) >= min_importance}
                       for n, imp in zip(g['ingredient'], g['importance'])]
        if any(i['required'] for i in ingredients):
            recipes.append({'recipe_id': int(rid), 'recipe': m['name'], 'category': m['category'],
                            'macro_category': m['macro_category'],
                            'area': None if m['area'] == 'Unknown' else m['area'], 'ingredients': ingredients})
    return sorted(recipes, key=lambda r: r['recipe'])


def n_edges(recipes):
    return sum(len(r['ingredients']) for r in recipes)


def synthetic_recipes(recipes, n, seed=SEED, p_swap=0.2):
    """n fake recipes with the same shape as the real ones: copy a random real recipe and replace each
    ingredient with probability p_swap by one drawn by popularity. Keeps the recipe sizes and the
    power-law ingredient degrees; the ingredient vocabulary and substitutes stay the real ones."""
    rng = random.Random(seed)
    pool = [i for r in recipes for i in r['ingredients']]          # popularity-weighted draws
    out = []
    for k in range(n):
        base = rng.choice(recipes)
        names, ings = set(), []
        for ing in base['ingredients']:
            new = rng.choice(pool) if rng.random() < p_swap else ing
            if new['name'] in names:
                new = ing if ing['name'] not in names else None
            if new is not None:
                names.add(new['name'])
                ings.append(dict(new))
        if any(i['required'] for i in ings):
            out.append({'recipe_id': k, 'recipe': f'synthetic {k:06d}', 'category': base['category'],
                        'macro_category': base['macro_category'], 'area': base['area'], 'ingredients': ings})
    return out


def sample_pantries(recipes, sizes=(1, 3, 5, 10, 20), per_size=6, seed=SEED):
    """Pantries drawn by popularity (common ingredients are more likely), fixed seed"""
    names, counts = np.unique([i['name'] for r in recipes for i in r['ingredients']], return_counts=True)
    rng = np.random.default_rng(seed)
    return [sorted(str(x) for x in rng.choice(names, size=s, replace=False, p=counts / counts.sum()))
            for s in sizes for _ in range(per_size)]


# ============================================================================================
# The four implementations of Q1 (recipes), Q2 (best next ingredient) and Q3 (greedy top-3 list)
# All return the same shapes so they can be compared with ==
#   Q1: {recipe_id: n_missing} for recipes with >= 1 ingredient covered and <= 2 required ones missing
#   Q2: {ingredient: (completes, nearly, value)} for every ingredient with completes > 0 or nearly > 0
#   Q3: [(ingredient, completes, value, cookable_total), ...] for k = 3 greedy steps
# "covered" = in the pantry (staples included) or, with substitutes on, one of its substitutes is.
# The structure only changes how the (ingredient, recipe) pairs are found; turning the pairs into a value
# is the same code for every method (best_rows), copied from recommend.best_next_ingredients.
# ============================================================================================

def ingredient_options(recipes, use_subs):
    """For each ingredient: what you could buy to cover it and its score, itself (1) or a substitute (its score)"""
    options = {}
    for r in recipes:
        for i in r['ingredients']:
            options[i['name']] = {i['name']: 1.0} | ({s['name']: s['score'] for s in i['subs']} if use_subs else {})
    return options


def best_rows(recipes, pos, completed, nearly):
    """completed: [(x, recipe index, substitute score)], nearly: [(x, recipe index)] -> Q2 dict.
    Same value formula and summation order as recommend.best_next_ingredients (taste = None)"""
    completes, near, partial = Counter(), Counter(), Counter()
    unlocked = defaultdict(list)
    for x, k in sorted(nearly, key=lambda t: t[1]):
        near[x] += 1
        partial[x] += R.NEARLY_CREDIT * R.recipe_value(recipes[k])
    for x, k, score in sorted(completed, key=lambda t: t[1]):
        completes[x] += 1
        unlocked[x].append((R.recipe_value(recipes[k]) * score, recipes[k]['category']))
    out = {}
    for x in set(completes) | set(near):
        value, seen = partial[x], Counter()
        for unlocked_value, category in sorted(unlocked[x], key=lambda u: -u[0]):
            seen[category] += 1
            value += unlocked_value / seen[category]
        out[x] = (completes[x], near[x], round(value, 2))
    return out


def pick_greedy(q2):
    """Same order as recommend.best_next_ingredients: highest value, then most completed, then name"""
    return min(q2, key=lambda x: (-q2[x][2], -q2[x][0], x)) if q2 else None


class Current:
    """database/recommend.py, called without graph context (Part 2 times the context)"""
    name = 'current'

    def __init__(self, recipes, use_subs):
        self.recipes, self.use_subs = recipes, use_subs

    def q1(self, pantry):
        return {row['recipe_id']: len(row['missing'])
                for row in R.rank_recipes(self.recipes, pantry, self.use_subs, max_missing=2)}

    def q2(self, pantry):
        return {row['ingredient']: (row['completes'], row['nearly'], row['value'])
                for row in R.best_next_ingredients(self.recipes, pantry, self.use_subs, top_n=10 ** 9)}

    def q3(self, pantry):
        return [(s['ingredient'], s['completes'], s['value'], s['cookable_total'])
                for s in R.shopping_list(self.recipes, pantry, self.use_subs, k=3)]


class Brute:
    """No structure: a table of (recipe, ingredient) rows. Every question is answered by re-scanning
    the whole table; Q2 tries every ingredient that exists, one by one (O(I * E))."""
    name = 'brute'

    def __init__(self, recipes, use_subs):
        self.recipes = recipes
        self.options = ingredient_options(recipes, use_subs)
        self.vocab = set().union(*self.options.values())
        self.df = pd.DataFrame([(k, i['name'], i['required']) for k, r in enumerate(recipes)
                                for i in r['ingredients']], columns=['k', 'ingredient', 'required'])
        self.req = self.df[self.df['required']]

    def covered(self, P):
        return {i for i, opts in self.options.items() if not opts.keys().isdisjoint(P)}

    def missing(self, P):
        """Required ingredients not covered, per recipe (index = recipe position)"""
        return (~self.req['ingredient'].isin(self.covered(P))).groupby(self.req['k']).sum()

    def q1(self, pantry):
        P = R.with_staples(pantry)
        touched = self.df['ingredient'].isin(self.covered(P)).groupby(self.df['k']).any()
        u = self.missing(P)
        keep = touched & (u <= 2)
        return {self.recipes[k]['recipe_id']: int(u[k]) for k in keep[keep].index}

    def q2(self, pantry):
        P = R.with_staples(pantry)
        u = self.missing(P)
        completed, nearly = [], []
        for x in sorted(self.vocab - P):
            u2 = self.missing(P | {x})
            for k in u.index[(u > 0) & (u2 == 0)]:
                miss = [i['name'] for i in self.recipes[k]['ingredients']
                        if i['required'] and self.options[i['name']].keys().isdisjoint(P)]
                completed.append((x, k, min(self.options[m][x] for m in miss)))
            nearly += [(x, k) for k in u.index[(u == 2) & (u2 == 1)]]
        return best_rows(self.recipes, None, completed, nearly)

    def q3(self, pantry):
        pantry, steps = set(pantry), []
        for _ in range(3):
            q2 = self.q2(pantry)
            x = pick_greedy(q2)
            if x is None:
                break
            pantry.add(x)
            steps.append((x, q2[x][0], q2[x][2], int((self.missing(R.with_staples(pantry)) == 0).sum())))
        return steps


class Matrix:
    """The bipartite graph as matrices: A[r, i] = recipe r contains i (all / required only),
    B[x, i] = buying x covers i (CAN_SUBSTITUTE edges + identity). Q1-Q2 are a few sparse products
    over the whole graph; only the substitute score of each completed (recipe, ingredient) pair is a loop."""
    name = 'matrix'

    def __init__(self, recipes, use_subs):
        self.recipes = recipes
        self.options = ingredient_options(recipes, use_subs)
        self.vocab = sorted(set().union(*self.options.values()) | R.STAPLES)
        self.col = {x: j for j, x in enumerate(self.vocab)}
        shape = (len(recipes), len(self.vocab))

        def incidence(only_required):
            pairs = [(k, self.col[i['name']]) for k, r in enumerate(recipes) for i in r['ingredients']
                     if i['required'] or not only_required]
            rows, cols = zip(*pairs)
            return sp.csr_array((np.ones(len(rows)), (rows, cols)), shape=shape)

        self.A_all, self.A_req = incidence(False), incidence(True)
        self.n_req = self.A_req.sum(axis=1)
        br = [self.col[x] for i, opts in self.options.items() for x in opts]
        bc = [self.col[i] for i, opts in self.options.items() for _ in opts]
        self.BT = sp.csr_array((np.ones(len(br)), (bc, br)), shape=(len(self.vocab),) * 2)   # BT[i, x]

    def state(self, P):
        p = np.zeros(len(self.vocab))
        p[[self.col[x] for x in P if x in self.col]] = 1
        cov = (self.BT @ p > 0).astype(float)            # covered_i = some x in P covers i
        return p, cov, self.n_req - self.A_req @ cov      # u = required ingredients missing per recipe

    def q1(self, pantry):
        _, cov, u = self.state(R.with_staples(pantry))
        keep = (self.A_all @ cov >= 1) & (u <= 2)
        return {self.recipes[k]['recipe_id']: int(u[k]) for k in np.nonzero(keep)[0]}

    def _q2(self, P, p, cov, u):
        U = self.A_req @ sp.diags_array(1 - cov)          # only the missing (recipe, ingredient) edges
        H = (U @ self.BT).tocoo()                         # H[r, x] = missing ingredients of r that x covers
        r, x, v = H.row, H.col, H.data
        ok = p[x] == 0
        done = ok & (v == u[r])
        U = U.tocsr()
        completed = []
        for k, j in zip(r[done], x[done]):
            name = self.vocab[j]
            completed.append((name, k, min(self.options[self.vocab[i]][name] for i in U.indices[U.indptr[k]:U.indptr[k + 1]])))
        near = ok & (u[r] == 2) & (v == 1)
        nearly = [(self.vocab[j], k) for k, j in zip(r[near], x[near])]
        return best_rows(self.recipes, None, completed, nearly)

    def q2(self, pantry):
        P = R.with_staples(pantry)
        return self._q2(P, *self.state(P))

    def q3(self, pantry):
        pantry, steps = set(pantry), []
        for _ in range(3):
            q2 = self.q2(pantry)
            x = pick_greedy(q2)
            if x is None:
                break
            pantry.add(x)
            steps.append((x, q2[x][0], q2[x][2], int((self.state(R.with_staples(pantry))[2] == 0).sum())))
        return steps


class Local:
    """Graph traversal. From each pantry node follow CAN_SUBSTITUTE backwards (what it covers), then
    CONTAINS backwards (which recipes use it). Only recipes next to the pantry are touched:
    O(sum of the degrees of the covered ingredients) instead of O(E). Q3 updates incrementally:
    buying x only changes the recipes next to the ingredients x covers."""
    name = 'local'

    def __init__(self, recipes, use_subs):
        self.recipes = recipes
        self.options = ingredient_options(recipes, use_subs)
        self.covers = defaultdict(set)                    # x -> ingredients x covers (reverse edges)
        for i, opts in self.options.items():
            for x in opts:
                self.covers[x].add(i)
        self.adj_all, self.adj_req = defaultdict(list), defaultdict(list)   # ingredient -> recipe positions
        self.n_req, self.req = [], []
        for k, r in enumerate(recipes):
            req = [i['name'] for i in r['ingredients'] if i['required']]
            self.req.append(req)
            self.n_req.append(len(req))
            for i in r['ingredients']:
                self.adj_all[i['name']].append(k)
                if i['required']:
                    self.adj_req[i['name']].append(k)
        # one purchase covers at most max_cover ingredients, so recipes missing more can't be completed;
        # recipes the pantry doesn't touch at all can still be completed if they are that small
        self.max_cover = max(len(v) for v in self.covers.values())
        self.small = [k for k, n in enumerate(self.n_req) if n <= self.max_cover]

    def state(self, P):
        covered = set()
        for x in P:
            covered |= self.covers.get(x, set())
        have = defaultdict(int)                           # covered required ingredients per touched recipe
        for i in covered:
            for k in self.adj_req[i]:
                have[k] += 1
        return covered, have

    def add(self, x, covered, have):
        for i in self.covers.get(x, set()) - covered:     # incremental: only the newly covered ingredients
            covered.add(i)
            for k in self.adj_req[i]:
                have[k] += 1

    def _q2(self, P, covered, have):
        cands = {k for k, h in have.items() if 0 < self.n_req[k] - h <= self.max_cover}
        cands.update(k for k in self.small if k not in have)
        completed, nearly = [], []
        for k in cands:
            miss = [i for i in self.req[k] if i not in covered]
            if not miss:
                continue
            opts = [self.options[m] for m in miss]
            both = set.intersection(*map(set, opts))
            completed += [(x, k, min(o[x] for o in opts)) for x in both - P]
            if len(miss) == 2:
                nearly += [(x, k) for x in set.union(*map(set, opts)) - both - P]
        return best_rows(self.recipes, None, completed, nearly)

    def q1(self, pantry):
        covered, have = self.state(R.with_staples(pantry))
        touched = {k for i in covered for k in self.adj_all[i]}
        return {self.recipes[k]['recipe_id']: self.n_req[k] - have[k] for k in touched
                if self.n_req[k] - have[k] <= 2}

    def q2(self, pantry):
        P = R.with_staples(pantry)
        return self._q2(P, *self.state(P))

    def q3(self, pantry):
        P = R.with_staples(pantry)
        covered, have = self.state(P)
        steps = []
        for _ in range(3):
            q2 = self._q2(P, covered, have)
            x = pick_greedy(q2)
            if x is None:
                break
            P.add(x)
            self.add(x, covered, have)
            steps.append((x, q2[x][0], q2[x][2], sum(1 for k, h in have.items() if h == self.n_req[k])))
        return steps


METHODS = [Brute, Current, Matrix, Local]
REFERENCE_ORDER = ['brute', 'matrix', 'local', 'current']   # references run first


# ============================================================================================
# Timing helpers
# ============================================================================================

def timed(f, repeats, warmup=True):
    """Runs f repeats times (after one warm-up run) and returns the result and the median in ms"""
    if warmup:
        f()
    times, out = [], None
    for _ in range(repeats):
        t = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t)
    return out, statistics.median(times) * 1000


def summarise(df, by):
    g = df.groupby(by)['ms']
    return pd.DataFrame({'median_ms': g.median(), 'p25_ms': g.quantile(.25), 'p75_ms': g.quantile(.75),
                         'all_correct': df.groupby(by)['correct'].all()}).round(3)


def show_diff(name, q, pantry, out, ref):
    if isinstance(out, dict):
        diff = {k: (out.get(k), ref.get(k)) for k in set(out) | set(ref) if out.get(k) != ref.get(k)}
        print(f"  ! {name} {q} differs for {pantry}: (got, expected) {dict(list(diff.items())[:3])}")
    else:
        print(f"  ! {name} {q} differs for {pantry}: got {out}, expected {ref}")


# ============================================================================================
# Part 1: real data
# ============================================================================================

def part1(recipes, pantries, use_subs, repeats):
    print(f"\n=== Part 1: Q1-Q3 on the real data ({len(recipes)} recipes, {n_edges(recipes)} edges, "
          f"{len(pantries)} pantries, substitutes {'on' if use_subs else 'off'}) ===")
    impls, rows = {}, []
    for M in METHODS:
        t = time.perf_counter()
        impls[M.name] = M(recipes, use_subs)
        rows.append({'query': 'setup', 'method': M.name, 'pantry_size': 0, 'pantry_id': -1,
                     'ms': (time.perf_counter() - t) * 1000, 'correct': True})

    for pid, pantry in enumerate(pantries):
        for q in ['q1', 'q2', 'q3']:
            ref, ms = timed(lambda: getattr(impls['brute'], q)(pantry), 1, warmup=False)
            rows.append({'query': q, 'method': 'brute', 'pantry_size': len(pantry), 'pantry_id': pid,
                         'ms': ms, 'correct': True})
            for name in ['current', 'matrix', 'local']:
                out, ms = timed(lambda: getattr(impls[name], q)(pantry), repeats)
                if out != ref:
                    show_diff(name, q, pantry, out, ref)
                rows.append({'query': q, 'method': name, 'pantry_size': len(pantry), 'pantry_id': pid,
                             'ms': ms, 'correct': out == ref})
        print(f"  pantry {pid + 1}/{len(pantries)} done", end='\r')

    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"part1_real_subs_{'on' if use_subs else 'off'}.csv", index=False)
    print(summarise(df, ['query', 'method']).to_string())
    print("\nMedian ms by pantry size (Q2):")
    print(df[df['query'] == 'q2'].pivot_table(index='pantry_size', columns='method', values='ms',
                                              aggfunc='median').round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, q, title in zip(axes, ['q1', 'q2', 'q3'], ['Q1 recipes', 'Q2 best next', 'Q3 top-3 list']):
        d = df[df['query'] == q]
        order = [m.name for m in METHODS]
        ax.boxplot([d[d['method'] == m]['ms'] for m in order], tick_labels=order)
        ax.set_yscale('log'); ax.set_title(title); ax.grid(axis='y', alpha=.3)
    axes[0].set_ylabel('ms per query (log)')
    fig.suptitle(f'Real data, {len(recipes)} recipes, {len(pantries)} pantries')
    fig.tight_layout(); fig.savefig(OUT / 'part1_real.png', dpi=150); plt.close(fig)
    return df


# ============================================================================================
# Part 2: the PageRank + Louvain context and its cold start
# ============================================================================================

def fresh(context):
    """Same graph and communities, empty PageRank cache (what a new Streamlit process starts with)"""
    return {**context, 'ppr': {}}


def app_page(recipes, pantry, ctx):
    """What app2.py computes when a pantry is entered (default settings, no liked recipes)"""
    return (R.best_next_ingredients(recipes, pantry, True, top_n=5, sub_context=ctx),
            R.shopping_list(recipes, pantry, True, k=3, sub_context=ctx),
            R.count_cookable(recipes, pantry, True),
            R.meal_plan(recipes, pantry, True, 2, ctx),
            R.rank_recipes(recipes, pantry, True, 2, sub_context=ctx))


def part2(recipes, pantries):
    print(f"\n=== Part 2: context-aware substitutes, PageRank + Louvain ({len(pantries)} pantries) ===")
    t = time.perf_counter()
    base = R.build_graph_context(recipes, method='ppr')   # graph + Louvain + precompute_ppr (the previous method)
    build_s = time.perf_counter() - t
    timing = fresh(base)
    t = time.perf_counter()
    R.precompute_ppr(timing)
    pre_s = time.perf_counter() - t
    G = base['graph']
    print(f"  build_graph_context: {build_s:.2f} s ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges), "
          f"of which precompute_ppr {pre_s:.2f} s")

    # before the fix: empty cache, recipe_ppr runs nx.pagerank for a recipe the first time it is needed.
    # Every pantry starts in a new process (empty cache), the worst case for a user
    cold_s, cold_runs = [], []
    for p in pantries:
        ctx = fresh(base)
        t = time.perf_counter()
        app_page(recipes, p, ctx)
        cold_s.append(time.perf_counter() - t)
        cold_runs.append(len(ctx['ppr']))
    print(f"  on demand (before the fix), first page: median {statistics.median(cold_s):.2f} s "
          f"(max {max(cold_s):.2f} s), PageRank runs median {statistics.median(cold_runs)} (max {max(cold_runs)})")

    # reference: networkx PageRank for every recipe (what on demand ends up with once the cache is full)
    nx_ctx = fresh(base)
    for r in recipes:
        R.recipe_ppr(nx_ctx, r['recipe_id'])
    reference = [app_page(recipes, p, nx_ctx) for p in pantries]
    _, on_demand_warm_ms = timed(lambda: app_page(recipes, pantries[0], nx_ctx), 5)

    # now: build_graph_context already filled the cache with precompute_ppr
    diff = max(abs(base['ppr'][rid][n] - nx_ctx['ppr'][rid].get(n, 0.0))
               for rid in base['ppr'] for n in base['ppr'][rid])
    now_s = []
    for p in pantries:
        ctx = fresh(base)
        ctx['ppr'] = dict(base['ppr'])                    # a new process right after start-up
        t = time.perf_counter()
        app_page(recipes, p, ctx)
        now_s.append(time.perf_counter() - t)
    same = all(app_page(recipes, p, base) == reference[i] for i, p in enumerate(pantries))
    _, now_warm_ms = timed(lambda: app_page(recipes, pantries[0], base), 5)
    print(f"  precomputed (now): max |difference| vs networkx {diff:.1e}, identical pages: {same}")

    _, plain_ms = timed(lambda: app_page(recipes, pantries[0], None), 5)
    changed = sum(R.rank_substitutes(base, r['recipe_id'], i['subs'])[0]['name'] != i['subs'][0]['name']
                  for r in recipes for i in r['ingredients'] if len(i['subs']) > 1)
    total = sum(1 for r in recipes for i in r['ingredients'] if len(i['subs']) > 1)
    print(f"  the context changes the top substitute in {changed}/{total} cases ({changed / total:.1%})")

    # the alternative: node2vec instead of PageRank + Louvain (no PageRank cache, vectors are trained at start-up)
    t = time.perf_counter()
    n2v = R.build_graph_context(recipes, method='node2vec')
    n2v_build_s = time.perf_counter() - t
    n2v_s = []
    for p in pantries:
        t = time.perf_counter()
        app_page(recipes, p, n2v)
        n2v_s.append(time.perf_counter() - t)
    _, n2v_warm_ms = timed(lambda: app_page(recipes, pantries[0], n2v), 5)
    n2v_changed = sum(R.rank_substitutes(n2v, r['recipe_id'], i['subs'], i['name'])[0]['name'] != i['subs'][0]['name']
                      for r in recipes for i in r['ingredients'] if len(i['subs']) > 1)
    print(f"  node2vec: build_graph_context {n2v_build_s:.2f} s (walks {n2v['n2v']['walk_s']:.2f} s, "
          f"word2vec {n2v['n2v']['train_s'] - n2v['n2v']['walk_s']:.2f} s), changes the top substitute in "
          f"{n2v_changed}/{total} cases ({n2v_changed / total:.1%})")

    df = pd.DataFrame([
        {'variant': 'on demand (before)', 'startup_s': build_s - pre_s, 'first_page_s': statistics.median(cold_s),
         'first_page_max_s': max(cold_s), 'later_pages_s': on_demand_warm_ms / 1000,
         'pagerank_runs_first_page': statistics.median(cold_runs), 'identical': True},
        {'variant': 'precomputed (now)', 'startup_s': build_s, 'first_page_s': statistics.median(now_s),
         'first_page_max_s': max(now_s), 'later_pages_s': now_warm_ms / 1000,
         'pagerank_runs_first_page': 0, 'identical': same},
        {'variant': 'node2vec (alternative)', 'startup_s': n2v_build_s, 'first_page_s': statistics.median(n2v_s),
         'first_page_max_s': max(n2v_s), 'later_pages_s': n2v_warm_ms / 1000, 'pagerank_runs_first_page': 0,
         'identical': False},
        {'variant': 'no graph context', 'startup_s': 0.0, 'first_page_s': plain_ms / 1000,
         'first_page_max_s': np.nan, 'later_pages_s': plain_ms / 1000, 'pagerank_runs_first_page': 0,
         'identical': False},
    ])
    df.to_csv(OUT / 'part2_pagerank.csv', index=False)
    print(df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.bar(df['variant'], df['first_page_s'], color=['#c0392b', COLORS['graph'], COLORS['n2v'], '#7f8c8d'])
    ax.tick_params(axis='x', labelsize=8)
    ax.set_yscale('log'); ax.set_ylabel('first page after start-up (s, log)')
    ax.set_title('Context-aware substitutes: cost of the first page')
    for k, v in enumerate(df['first_page_s']):
        ax.text(k, v, f'{v:.3g} s', ha='center', va='bottom')
    fig.tight_layout(); fig.savefig(OUT / 'part2_pagerank.png', dpi=150); plt.close(fig)
    return df


# ============================================================================================
# Part 3: scaling on synthetic data
# ============================================================================================

def part3(recipes, sizes, n_pantries, use_subs, budget_s):
    print(f"\n=== Part 3: scaling, synthetic datasets {sizes}, {n_pantries} pantries each ===")
    rows, too_slow = [], set()
    for n in sizes:
        data = synthetic_recipes(recipes, n)
        pantries = sample_pantries(data, sizes=(3, 5, 10), per_size=max(1, n_pantries // 3))
        E = n_edges(data)
        impls = {}
        for M in METHODS:
            if M.name in too_slow:
                continue
            t = time.perf_counter()
            impls[M.name] = M(data, use_subs)
            rows.append({'n_recipes': n, 'n_edges': E, 'query': 'setup', 'method': M.name,
                         'ms': (time.perf_counter() - t) * 1000, 'correct': True})
        refs = {}
        for q in ['q1', 'q2', 'q3']:
            for name in sorted(impls, key=REFERENCE_ORDER.index):
                if name in too_slow:
                    continue
                times, ok = [], True
                for pid, pantry in enumerate(pantries):
                    out, ms = timed(lambda: getattr(impls[name], q)(pantry),
                                    1 if name in ('brute', 'current') else 3,
                                    warmup=name not in ('brute', 'current'))
                    times.append(ms)
                    if name in ('brute', 'matrix') and (q, pid) not in refs:
                        refs[(q, pid)] = out      # brute force while it runs, then matrix (checked against it)
                    ok &= out == refs[(q, pid)]
                rows.append({'n_recipes': n, 'n_edges': E, 'query': q, 'method': name,
                             'ms': statistics.median(times), 'correct': ok})
                if max(times) / 1000 > budget_s:
                    too_slow.add(name)                    # skip bigger sizes for this method
        print(f"  {n:>7} recipes, {E:>8} edges done" + (f" (stopping {sorted(too_slow)})" if too_slow else ''))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'part3_scaling.csv', index=False)
    print(df[df['query'] != 'setup'].pivot_table(index=['query', 'n_recipes'], columns='method',
                                                 values='ms').round(2).to_string())
    print("\nFitted exponent b in time ~ edges^b (1 = linear):")
    fits = []
    for (q, m), d in df[df['query'] != 'setup'].groupby(['query', 'method']):
        if len(d) >= 3:
            b = np.polyfit(np.log(d['n_edges']), np.log(d['ms']), 1)[0]
            fits.append({'query': q, 'method': m, 'exponent': round(b, 2), 'points': len(d)})
    if fits:
        fits = pd.DataFrame(fits)
        fits.to_csv(OUT / 'part3_exponents.csv', index=False)
        print(fits.pivot(index='method', columns='query', values='exponent').to_string())
    else:
        print("  (needs at least 3 sizes)")
    print("Correct (same answer as the reference) per method and query:")
    print(df[df['query'] != 'setup'].groupby(['method', 'query'])['correct'].all().unstack().to_string())

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, q, title in zip(axes, ['q1', 'q2', 'q3'], ['Q1 recipes', 'Q2 best next', 'Q3 top-3 list']):
        for m in [M.name for M in METHODS]:
            d = df[(df['query'] == q) & (df['method'] == m)]
            if len(d):
                ax.plot(d['n_edges'], d['ms'], 'o-', label=m)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(title); ax.set_xlabel('recipe-ingredient edges')
        ax.grid(alpha=.3, which='both')
    axes[0].set_ylabel('median ms per query'); axes[0].legend()
    fig.tight_layout(); fig.savefig(OUT / 'part3_scaling.png', dpi=150); plt.close(fig)
    return df


# ============================================================================================
# Part 4: Neo4j, scanning every recipe vs starting from the pantry nodes (Q1, substitutes off)
# ============================================================================================

CYPHER_SCAN = '''
MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
WITH r, sum(CASE WHEN i.name IN $pantry THEN 1 ELSE 0 END) AS have,
        sum(CASE WHEN c.importance >= $min_imp THEN 1 ELSE 0 END) AS required,
        sum(CASE WHEN c.importance >= $min_imp AND NOT i.name IN $pantry THEN 1 ELSE 0 END) AS missing
WHERE required > 0 AND have > 0 AND missing <= 2
RETURN r.recipe_id AS rid, missing'''

CYPHER_LOCAL = '''
MATCH (i:Ingredient {is_staple: false})<-[:CONTAINS]-(r:Recipe) WHERE i.name IN $pantry
WITH DISTINCT r
MATCH (r)-[c:CONTAINS]->(j:Ingredient {is_staple: false})
WITH r, sum(CASE WHEN c.importance >= $min_imp THEN 1 ELSE 0 END) AS required,
        sum(CASE WHEN c.importance >= $min_imp AND NOT j.name IN $pantry THEN 1 ELSE 0 END) AS missing
WHERE required > 0 AND missing <= 2
RETURN r.recipe_id AS rid, missing'''


def part4(recipes, pantries, repeats):
    print("\n=== Part 4: Neo4j (Q1, substitutes off) ===")
    driver = R.get_driver()
    t = time.perf_counter()
    R.load_recipes(driver)
    print(f"  recommend.load_recipes over the network: {time.perf_counter() - t:.2f} s")
    reference = Local(recipes, use_subs=False)
    rows = []
    for pid, pantry in enumerate(pantries):
        ref = reference.q1(pantry)
        for name, query in [('cypher scan', CYPHER_SCAN), ('cypher from pantry', CYPHER_LOCAL)]:
            server, wall, out = [], [], None
            for _ in range(repeats + 1):
                t = time.perf_counter()
                records, summary, _ = driver.execute_query(query, pantry=pantry, min_imp=R.DEFAULT_IMPORTANCE)
                wall.append((time.perf_counter() - t) * 1000)
                server.append(summary.result_available_after + summary.result_consumed_after)
                out = {rec['rid']: rec['missing'] for rec in records}
            rows.append({'method': name, 'pantry_size': len(pantry), 'pantry_id': pid,
                         'server_ms': statistics.median(server[1:]), 'wall_ms': statistics.median(wall[1:]),
                         'correct': out == ref})
    driver.close()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'part4_neo4j.csv', index=False)
    print(df.groupby('method')[['server_ms', 'wall_ms']].median().round(1).to_string())
    print(f"  same answer as the Python version: {df['correct'].all()}")
    return df


# ============================================================================================
# Part 5: Personalized PageRank + Louvain (current) vs node2vec + k-means, quality
# ============================================================================================

N2V_CONFIGS = {                       # p = return, q = in-out; this graph is bipartite (see database/embeddings.py)
    'DeepWalk p=1 q=1': {'p': 1.0, 'q': 1.0},
    'node2vec q=0.5': {'p': 1.0, 'q': 0.5},   # walks move outward: cuisine-level similarity
    'node2vec q=2': {'p': 1.0, 'q': 2.0},     # walks stay local: nodes with the same neighbours
}
APP_N2V = 'node2vec q=0.5'            # = embeddings.N2V_DEFAULTS, what method='node2vec' uses in the app
COLORS = {'graph': '#2a78d6', 'n2v': '#1baf7a', 'baseline': '#a3a29b', 'ink': '#52514e'}   # dataviz slots 1, 3, gray


def ranking_metrics(scores, relevant, k=10):
    """Standard ranking metrics for one query: candidates sorted by score (best first, ties by position)"""
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=-np.inf)
    rel = np.asarray(relevant, dtype=bool)
    hits = np.flatnonzero(rel[np.lexsort((np.arange(len(scores)), -scores))])    # 0-based ranks of the relevant
    n_rel, n_neg = len(hits), len(scores) - len(hits)
    if not n_rel:
        return None
    dcg = sum(1 / np.log2(h + 2) for h in hits if h < k)
    idcg = sum(1 / np.log2(j + 2) for j in range(min(k, n_rel)))
    return {'AP': float(np.mean(np.arange(1, n_rel + 1) / (hits + 1))),
            'NDCG@10': dcg / idcg,
            'Hit@10': float(hits[0] < k),
            'Recall@10': float((hits < k).sum() / n_rel),
            'MRR': 1 / (hits[0] + 1),
            'AUC': float(1 - np.mean(hits - np.arange(n_rel)) / n_neg) if n_neg else np.nan}


def n2v_context(base, name, seed):
    """A copy of base (same graph and Louvain) with node2vec trained for one configuration and seed"""
    ctx = R.add_node2vec(dict(base), seed=seed, **N2V_CONFIGS[name])
    return R.with_method(ctx, 'node2vec')


def masked_split(recipes, frac=0.25, min_size=10, seed=SEED):
    """frac of the recipes of every area with >= min_size recipes go to the test set and lose their area AND
    category edges, so they are only connected to their ingredients. Nothing can find them through a label."""
    rng = random.Random(seed)
    by_area = defaultdict(list)
    for r in recipes:
        if r['area']:
            by_area[r['area']].append(r['recipe_id'])
    test = set()
    for ids in by_area.values():
        if len(ids) >= min_size:
            test |= set(rng.sample(sorted(ids), round(frac * len(ids))))
    masked = [r | {'area': None, 'category': None} if r['recipe_id'] in test else r for r in recipes]
    return masked, test


def taste_queries(recipes, test, label, trials, n_liked=5, min_test=3, seed=SEED):
    """Simulated users: 5 liked recipes that share a label (area or category) and are not masked.
    Relevant = the masked recipes with that label. Returns [(label value, liked ids)]"""
    rng = random.Random(seed)
    train, held = defaultdict(list), defaultdict(list)
    for r in recipes:
        if r[label]:
            (held if r['recipe_id'] in test else train)[r[label]].append(r['recipe_id'])
    return [(value, rng.sample(sorted(train[value]), n_liked))
            for value in sorted(held) if len(held[value]) >= min_test and len(train[value]) >= n_liked
            for _ in range(trials)]


def batched_ppr(G, seed_nodes, alpha=0.85, tol=1e-6, max_iter=100):
    """Personalized PageRank from many seed nodes at once (same matrix and dangling rule as recommend.precompute_ppr).
    Returns the node list and a (seeds x nodes) array."""
    nodes = list(G)
    N, index = len(nodes), {n: k for k, n in enumerate(nodes)}
    A = nx.to_scipy_sparse_array(G, nodelist=nodes, weight='weight', dtype=float)
    S = A.sum(axis=1)
    dangling = S == 0
    PT = sp.csr_array(sp.diags_array(np.divide(1.0, S, out=np.zeros(N), where=~dangling)) @ A).T.tocsr()
    pers = np.zeros((len(seed_nodes), N))
    pers[np.arange(len(seed_nodes)), [index[n] for n in seed_nodes]] = 1.0
    X = np.full((len(seed_nodes), N), 1.0 / N)
    for _ in range(max_iter):
        new = alpha * ((PT @ X.T).T + X[:, dangling].sum(axis=1, keepdims=True) * pers) + (1 - alpha) * pers
        done = (np.abs(new - X).sum(axis=1) < N * tol).all()
        X = new
        if done:
            break
    return nodes, X


def summarise_metrics(df, by, metrics):
    """mean over queries per (method, seed), then mean and std over the seeds"""
    per_seed = df.groupby(by + ['method', 'seed'])[metrics].mean()
    out = per_seed.groupby(by + ['method']).agg(['mean', 'std'])
    out.columns = [f'{m} {s}' for m, s in out.columns]
    return out.round(3)


def method_order(names):
    first = ['random', 'popularity', 'ingredient Jaccard', 'ingredient TF-IDF', 'co-occurrence', 'PPR (current)']
    return [m for m in first if m in names] + [m for m in N2V_CONFIGS if m in names]


def bar_color(name):
    return COLORS['graph'] if name.startswith('PPR') else COLORS['n2v'] if name in N2V_CONFIGS else COLORS['baseline']


def hbar_panels(summary, panels, path, title):
    """One horizontal bar chart per (task, metric); mean over seeds with the seed std as a whisker"""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (task, metric) in zip(axes, panels):
        d = summary.loc[task] if task is not None else summary
        order = method_order(list(d.index))[::-1]
        mean, std = d.loc[order, f'{metric} mean'], d.loc[order, f'{metric} std'].fillna(0)
        y = np.arange(len(order))
        ax.barh(y, mean, height=0.6, color=[bar_color(m) for m in order], edgecolor='white', linewidth=2)
        ax.errorbar(mean, y, xerr=std, fmt='none', ecolor=COLORS['ink'], elinewidth=1, capsize=2)
        for yy, v, s in zip(y, mean, std):
            ax.text(v + s + 0.01, yy, f'{v:.2f}', va='center', fontsize=8, color=COLORS['ink'])
        ax.set_yticks(y, order, fontsize=8)
        ax.set_xlim(0, 1.12)
        ax.set_title(f'{task}: {metric}' if task else metric, fontsize=10)
        ax.grid(axis='x', alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def part5(recipes, pantries, seeds, trials):
    print(f"\n=== Part 5: PageRank + Louvain (current) vs node2vec + k-means, quality "
          f"(node2vec {list(N2V_CONFIGS)}, seeds {seeds}) ===")
    by_id = {r['recipe_id']: r for r in recipes}
    ing_sets = {r['recipe_id']: {i['name'] for i in r['ingredients']} for r in recipes}
    rng = np.random.default_rng(SEED)
    train_rows = []

    # ---- 5.1 taste on a masked graph ----
    masked, test = masked_split(recipes)
    base_m = R.build_graph_context(masked, method='ppr')   # PPR + Louvain on the masked graph
    n2v_m = {}
    for name in N2V_CONFIGS:
        for s in seeds:
            n2v_m[name, s] = n2v_context(base_m, name, s)
            train_rows.append({'graph': 'masked', 'config': name, 'seed': s, 'walk_s': n2v_m[name, s]['n2v']['walk_s'],
                               'train_s': n2v_m[name, s]['n2v']['train_s']})
    candidates = sorted(test)
    cand_nodes = [('R', c) for c in candidates]
    # content-based baseline without a graph: recipes as importance x IDF ingredient vectors, cosine to the liked ones
    vocab = sorted({i['name'] for r in recipes for i in r['ingredients']})
    col_of = {n: k for k, n in enumerate(vocab)}
    row_of = {r['recipe_id']: k for k, r in enumerate(recipes)}
    tfidf = np.zeros((len(recipes), len(vocab)))
    for r in recipes:
        for i in r['ingredients']:
            tfidf[row_of[r['recipe_id']], col_of[i['name']]] = i['importance']
    tfidf *= np.log(len(recipes) / (tfidf > 0).sum(axis=0))
    tfidf /= np.maximum(np.linalg.norm(tfidf, axis=1, keepdims=True), 1e-12)
    cand_rows = [row_of[c] for c in candidates]
    rows = []
    for label in ['area', 'category']:
        queries = taste_queries(recipes, test, label, trials)
        for qid, (value, liked) in enumerate(queries):
            relevant = [by_id[c][label] == value for c in candidates]
            seed_nodes = {('R', x): 1.0 for x in liked}
            scored = {('random', 0): rng.random(len(candidates)),
                      ('ingredient Jaccard', 0): [np.mean([len(ing_sets[c] & ing_sets[x]) / len(ing_sets[c] | ing_sets[x])
                                                           for x in liked]) for c in candidates],
                      ('ingredient TF-IDF', 0): tfidf[cand_rows] @ tfidf[[row_of[x] for x in liked]].mean(axis=0)}
            ppr = R.taste_raw(base_m, seed_nodes, 'ppr')
            scored['PPR (current)', 0] = [ppr[n] for n in cand_nodes]
            for (name, s), ctx in n2v_m.items():
                raw = R.taste_raw(ctx, seed_nodes, 'node2vec')
                scored[name, s] = [raw[n] for n in cand_nodes]
            for (method, s), sc in scored.items():
                m = ranking_metrics(sc, relevant)
                rows.append({'task': f'same {label}', 'query': qid, 'target': value, 'method': method, 'seed': s,
                             'n_relevant': sum(relevant)} | m)
        print(f"  5.1 taste, same {label}: {len(queries)} queries over {len({q[0] for q in queries})} "
              f"{'categories' if label == 'category' else 'areas'}, {len(candidates)} masked candidate recipes")
    taste_df = pd.DataFrame(rows)
    taste_df.to_csv(OUT / 'part5_taste.csv', index=False)
    taste_sum = summarise_metrics(taste_df, ['task'], ['NDCG@10', 'AP', 'AUC'])
    print(taste_sum.to_string())
    hbar_panels(taste_sum, [('same area', 'NDCG@10'), ('same area', 'AUC'), ('same category', 'NDCG@10'),
                            ('same category', 'AUC')], OUT / 'part5_taste.png',
                'Taste: 5 liked recipes, find the masked recipes of the same area / category')

    # ---- full graph contexts for the rest ----
    base = R.build_graph_context(recipes, method='ppr')
    G = base['graph']
    n2v_full = {}
    for name in N2V_CONFIGS:
        for s in seeds:
            n2v_full[name, s] = n2v_context(base, name, s)
            train_rows.append({'graph': 'full', 'config': name, 'seed': s, 'walk_s': n2v_full[name, s]['n2v']['walk_s'],
                               'train_s': n2v_full[name, s]['n2v']['train_s']})
    train_df = pd.DataFrame(train_rows)
    print("  node2vec training time (s), median over seeds:")
    print(train_df.groupby(['graph', 'config'])[['walk_s', 'train_s']].median().round(2).to_string())

    # ---- 5.2 substitutes as link prediction ----
    ingredients = [n for n in G if n[0] == 'I']
    ing_index = {n: k for k, n in enumerate(ingredients)}
    truth = {}
    for r in recipes:
        for i in r['ingredients']:
            subs = {('I', s['name']) for s in i['subs'] if ('I', s['name']) in G and s['name'] != i['name']}
            if subs:
                truth[('I', i['name'])] = subs
    queries = sorted(truth)
    nodes, X = batched_ppr(G, queries)
    col = [nodes.index(n) for n in ingredients]
    incidence = np.zeros((len(ingredients), len(recipes)))
    for k, r in enumerate(recipes):
        for i in r['ingredients']:
            incidence[ing_index[('I', i['name'])], k] = i['importance']
    incidence /= np.maximum(np.linalg.norm(incidence, axis=1, keepdims=True), 1e-12)
    cooc = incidence @ incidence.T
    degree = np.array([G.degree(n, weight='weight') for n in ingredients])
    rows = []
    for qid, q in enumerate(queries):
        relevant = [n in truth[q] for n in ingredients]
        own = ing_index[q]
        scored = {('random', 0): rng.random(len(ingredients)), ('popularity', 0): degree.astype(float),
                  ('co-occurrence', 0): cooc[own].copy(), ('PPR (current)', 0): X[qid, col].copy()}
        for (name, s), ctx in n2v_full.items():
            emb = ctx['n2v']
            scored[name, s] = emb['vectors'][[emb['index'][n] for n in ingredients]] @ emb['vectors'][emb['index'][q]]
        for (method, s), sc in scored.items():
            sc = np.asarray(sc, dtype=float)
            sc[own] = -np.inf                         # the ingredient itself is not a candidate
            m = ranking_metrics(sc, relevant)
            rows.append({'query': q[1], 'method': method, 'seed': s, 'n_relevant': sum(relevant)} | m)
    subs_df = pd.DataFrame(rows)
    subs_df.to_csv(OUT / 'part5_substitutes.csv', index=False)
    subs_df['task'] = 'substitutes'
    subs_sum = summarise_metrics(subs_df, ['task'], ['Hit@10', 'Recall@10', 'MRR'])
    print(f"\n  5.2 substitutes: {len(queries)} ingredients with Gemini substitutes (score >= {R.MIN_SUB_SCORE}), "
          f"ranked among {len(ingredients) - 1} ingredients")
    print(subs_sum.to_string())
    hbar_panels(subs_sum, [('substitutes', 'Hit@10'), ('substitutes', 'Recall@10'), ('substitutes', 'MRR')],
                OUT / 'part5_substitutes.png', 'Substitutes: rank all ingredients, are the Gemini substitutes on top?')

    # ---- 5.3 the context-aware substitute in the app ----
    app_n2v = n2v_full[APP_N2V, seeds[0]]
    pairs = [(r, i) for r in recipes for i in r['ingredients'] if len(i['subs']) > 1]
    rows = []
    for r, i in pairs:
        p = R.rank_substitutes(base, r['recipe_id'], i['subs'], i['name'])
        n = R.rank_substitutes(app_n2v, r['recipe_id'], i['subs'], i['name'])
        others = [R.rank_substitutes(n2v_full[APP_N2V, s], r['recipe_id'], i['subs'], i['name'])[0]['name']
                  for s in seeds[1:]]
        order_p, order_n = [x['name'] for x in p], [x['name'] for x in n]
        tau = kendall_tau(order_p, order_n)
        rows.append({'recipe': r['recipe'], 'area': r['area'], 'category': r['category'], 'ingredient': i['name'],
                     'n_subs': len(i['subs']), 'gemini_top': i['subs'][0]['name'], 'ppr_top': order_p[0],
                     'n2v_top': order_n[0], 'kendall_tau': tau,
                     'n2v_top_same_other_seeds': np.mean([o == order_n[0] for o in others]) if others else np.nan})
    ctx_df = pd.DataFrame(rows)
    ctx_df.to_csv(OUT / 'part5_context_substitutes.csv', index=False)
    print(f"\n  5.3 context-aware substitutes in the app ({len(pairs)} recipe-ingredient pairs with >= 2 substitutes):")
    print(f"    top substitute changed vs Gemini:  PPR {np.mean(ctx_df.ppr_top != ctx_df.gemini_top):.1%}, "
          f"node2vec {np.mean(ctx_df.n2v_top != ctx_df.gemini_top):.1%}")
    print(f"    PPR and node2vec pick the same top substitute: {np.mean(ctx_df.ppr_top == ctx_df.n2v_top):.1%}, "
          f"mean Kendall tau of the full order {ctx_df.kendall_tau.mean():.2f}")
    if len(seeds) > 1:
        print(f"    node2vec top substitute unchanged with another training seed: "
              f"{ctx_df.n2v_top_same_other_seeds.mean():.1%}")
    disagree = ctx_df[ctx_df.ppr_top != ctx_df.n2v_top].sample(frac=1, random_state=SEED).head(60).reset_index(drop=True)
    flip = np.random.default_rng(SEED).random(len(disagree)) < 0.5
    blind = disagree[['recipe', 'area', 'category', 'ingredient']].copy()
    blind['option_a'] = np.where(flip, disagree.n2v_top, disagree.ppr_top)
    blind['option_b'] = np.where(flip, disagree.ppr_top, disagree.n2v_top)
    blind['better (a/b/same)'] = ''
    blind.to_csv(OUT / 'part5_sub_disagreements_blind.csv', index_label='id')
    pd.DataFrame({'option_a': np.where(flip, 'node2vec', 'PPR'), 'option_b': np.where(flip, 'PPR', 'node2vec')}
                 ).to_csv(OUT / 'part5_sub_disagreements_key.csv', index_label='id')
    print(f"    {len(blind)} disagreements for blind rating: part5_sub_disagreements_blind.csv (key in *_key.csv)")

    # ---- 5.4 clusters ----
    from sklearn.metrics import normalized_mutual_info_score as nmi
    recipe_nodes = [('R', r['recipe_id']) for r in recipes]
    with_area = [n for n in recipe_nodes if by_id[n[1]]['area']]
    with_macro = [n for n in recipe_nodes if by_id[n[1]]['macro_category']]

    def cluster_row(method, s, node_to_comm):
        groups = defaultdict(set)
        for node, c in node_to_comm.items():
            groups[c].add(node)
        return {'method': method, 'seed': s, 'clusters': len(groups),
                'largest_share': max(map(len, groups.values())) / len(node_to_comm),
                'modularity': nx.community.modularity(G, list(groups.values()), weight='weight'),
                'NMI area': nmi([by_id[n[1]]['area'] for n in with_area], [node_to_comm[n] for n in with_area]),
                'NMI macro': nmi([by_id[n[1]]['macro_category'] for n in with_macro],
                                 [node_to_comm[n] for n in with_macro])}

    rows = [cluster_row('Louvain (current)', 0, base['node_to_comm'])]
    rows += [cluster_row(f'k-means on {name}', s, ctx['n2v_comm']) for (name, s), ctx in n2v_full.items()]
    clus_df = pd.DataFrame(rows)
    clus_df.to_csv(OUT / 'part5_clusters.csv', index=False)
    print("\n  5.4 clusters (k-means uses as many clusters as Louvain found):")
    print(clus_df.groupby('method').mean(numeric_only=True).drop(columns='seed').round(3).to_string())

    # ---- 5.5 effect on what the app shows ----
    rows = []
    like_rng = random.Random(SEED)
    for pid, pantry in enumerate(pantries):
        liked = like_rng.sample([r['recipe_id'] for r in recipes], 3)
        tp, tn = R.taste_scores(base, liked), R.taste_scores(app_n2v, liked)
        top_p, top_n = (set(sorted((i for i in t if i not in liked), key=lambda i: -t[i])[:10]) for t in (tp, tn))
        common = sorted(set(tp) - set(liked))
        rp = R.rank_recipes(recipes, pantry, True, 2, base, tp)
        rn = R.rank_recipes(recipes, pantry, True, 2, app_n2v, tn)
        bp = R.best_next_ingredients(recipes, pantry, True, 5, tp, base)
        bn = R.best_next_ingredients(recipes, pantry, True, 5, tn, app_n2v)
        sp_ = [x['ingredient'] for x in R.shopping_list(recipes, pantry, True, 3, tp, base)]
        sn = [x['ingredient'] for x in R.shopping_list(recipes, pantry, True, 3, tn, app_n2v)]
        ids_p, ids_n = [x['recipe_id'] for x in rp], [x['recipe_id'] for x in rn]
        row = {'pantry_id': pid, 'pantry_size': len(pantry),
               'taste top-10 overlap': len(top_p & top_n) / 10,
               'taste spearman': float(pd.Series([tp[i] for i in common]).corr(pd.Series([tn[i] for i in common]),
                                                                              method='spearman')),
               'table top-10 overlap': len(set(ids_p[:10]) & set(ids_n[:10])) / max(1, min(10, len(ids_p))),
               'table kendall tau': kendall_tau(ids_p, ids_n),
               'same best ingredient': bool(bp and bn and bp[0]['ingredient'] == bn[0]['ingredient']),
               'best top-5 overlap': len({x['ingredient'] for x in bp} & {x['ingredient'] for x in bn}) / max(1, len(bp)),
               'same shopping list': sp_ == sn}
        for label, ctx, taste, variety in [('PPR + Jaccard variety (current)', base, tp, 'jaccard'),
                                           ('node2vec + Jaccard variety', app_n2v, tn, 'jaccard'),
                                           ('node2vec + node2vec variety', app_n2v, tn, 'node2vec')]:
            plan = R.meal_plan(recipes, pantry, True, 2, ctx, taste, variety=variety)
            sets = [ing_sets[x['recipe_id']] for x in plan]
            jac = [len(a & b) / len(a | b) for k, a in enumerate(sets) for b in sets[k + 1:]]
            rows.append(row | {'plan': label, 'days': len(plan),
                               'mean match': np.mean([x['match'] for x in plan]) if plan else np.nan,
                               'mean pairwise Jaccard': np.mean(jac) if jac else np.nan,
                               'categories': len({by_id[x['recipe_id']]['category'] for x in plan}),
                               'areas': len({by_id[x['recipe_id']]['area'] for x in plan}),
                               'items to buy': len({m for x in plan for m in x['missing']})})
    app_df = pd.DataFrame(rows)
    app_df.to_csv(OUT / 'part5_app_effect.csv', index=False)
    agree = app_df.drop_duplicates('pantry_id')
    print(f"\n  5.5 same {len(pantries)} pantries with 3 liked recipes each, PPR vs node2vec ({APP_N2V}):")
    print(agree[['taste top-10 overlap', 'taste spearman', 'table top-10 overlap', 'table kendall tau',
                 'same best ingredient', 'best top-5 overlap', 'same shopping list']].mean().round(3).to_string())
    print("  meal plan (5 days), mean over pantries (lower Jaccard = more varied):")
    print(app_df.groupby('plan')[['days', 'mean match', 'mean pairwise Jaccard', 'categories', 'areas',
                                  'items to buy']].mean().round(3).to_string())

    # ---- 5.6 stability across node2vec seeds ----
    if len(seeds) > 1:
        rows = []
        for liked in [like_rng.sample([r['recipe_id'] for r in recipes], 3) for _ in range(20)]:
            tops = {s: set(sorted((i for i, v in t.items() if i not in liked), key=lambda i: -t[i])[:10])
                    for s in seeds for t in [R.taste_scores(n2v_full[APP_N2V, s], liked)]}
            rows += [len(tops[a] & tops[b]) / 10 for k, a in enumerate(seeds) for b in seeds[k + 1:]]
        print(f"\n  5.6 stability: taste top-10 overlap between node2vec seeds {np.mean(rows):.1%} "
              f"(PPR is deterministic: 100%)")

    # ---- embedding map (t-SNE of the recipe vectors, the 3 biggest macro categories coloured) ----
    from sklearn.manifold import TSNE
    emb = app_n2v['n2v']
    xy = TSNE(n_components=2, random_state=SEED, init='pca', perplexity=30).fit_transform(
        emb['vectors'][[emb['index'][n] for n in recipe_nodes]])
    macro = [by_id[n[1]]['macro_category'] or 'Other' for n in recipe_nodes]
    top3 = [m for m, _ in Counter(macro).most_common() if m != 'Other'][:3]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    other = np.array([m not in top3 for m in macro])
    ax.scatter(xy[other, 0], xy[other, 1], s=10, color='#c9c8c1', label='Other', linewidths=0)
    for m, c in zip(top3, ['#2a78d6', '#eb6834', '#1baf7a']):
        sel = np.array([x == m for x in macro])
        ax.scatter(xy[sel, 0], xy[sel, 1], s=14, color=c, label=m, edgecolors='white', linewidths=0.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='best')
    ax.set_title(f'Recipe vectors ({APP_N2V}), t-SNE', fontsize=10)
    fig.tight_layout(); fig.savefig(OUT / 'part5_embedding_map.png', dpi=150); plt.close(fig)
    return taste_df, subs_df, ctx_df, clus_df, app_df


# ============================================================================================
# Part 6: does the graph change what the app shows? (graph context on vs off)
# ============================================================================================

@contextlib.contextmanager
def substitute_context(on=True):
    """Parts 2 and 6 measure the graph part of the substitute score, which the app has switched off
    (recommend.SUBSTITUTE_CONTEXT = False). This turns it on for their run only."""
    old, R.SUBSTITUTE_CONTEXT = R.SUBSTITUTE_CONTEXT, on
    try:
        yield
    finally:
        R.SUBSTITUTE_CONTEXT = old


def swap_names(row):
    """The substitutes a recipe row uses, without their scores: 'lard instead of butter (0.85)' -> ('lard', 'butter')"""
    return tuple(sorted(tuple(s.rsplit(' (', 1)[0].split(' instead of ')) for s in row['swaps']))


def part6(recipes, pantries):
    print(f"\n=== Part 6: does the graph change what the app shows? ({len(pantries)} pantries, 3 liked recipes each) ===")
    base = R.build_graph_context(recipes, method='ppr')
    n2v = R.build_graph_context(recipes, method='node2vec')
    like_rng = random.Random(SEED)                          # the same liked recipes as Part 5.5
    ids = [r['recipe_id'] for r in recipes]
    rows = []
    for pid, pantry in enumerate(pantries):
        liked = like_rng.sample(ids, 3)
        variants = {'no graph': (None, None),
                    'PPR, substitutes only': (base, None),
                    'PPR, substitutes + taste': (base, R.taste_scores(base, liked)),
                    'node2vec, substitutes only': (n2v, None),
                    'node2vec, substitutes + taste': (n2v, R.taste_scores(n2v, liked))}
        out = {}
        for name, (ctx, taste) in variants.items():
            table = R.rank_recipes(recipes, pantry, True, 2, ctx, taste)
            out[name] = {'table': [x['recipe_id'] for x in table],
                         'swaps': {x['recipe_id']: swap_names(x) for x in table if x['swaps']},
                         'match': {x['recipe_id']: x['match'] for x in table},
                         'best': [x['ingredient'] for x in R.best_next_ingredients(recipes, pantry, True, 5, taste, ctx)],
                         'shop': [x['ingredient'] for x in R.shopping_list(recipes, pantry, True, 3, taste, ctx)],
                         'plan': [x['recipe_id'] for x in R.meal_plan(recipes, pantry, True, 2, ctx, taste)]}
        ref = out['no graph']
        for name, o in out.items():
            if name == 'no graph':
                continue
            with_swap = list(ref['swaps'])
            rows.append({'pantry_id': pid, 'pantry_size': len(pantry), 'variant': name,
                         'recipes in table': len(ref['table']),
                         'recipes with a swap': len(with_swap),
                         'swap changed': (np.mean([ref['swaps'][r] != o['swaps'].get(r) for r in with_swap])
                                          if with_swap else np.nan),
                         'mean |match change|': (np.mean([abs(ref['match'][r] - o['match'][r]) for r in ref['match']])
                                                 if ref['match'] else np.nan),
                         'table top-10 overlap': (len(set(ref['table'][:10]) & set(o['table'][:10])) /
                                                  max(1, min(10, len(ref['table'])))),
                         'table kendall tau': kendall_tau(ref['table'], o['table']),
                         'same best ingredient': bool(ref['best'][:1] == o['best'][:1]),
                         'best top-5 overlap': len(set(ref['best']) & set(o['best'])) / max(1, len(ref['best'])),
                         'same shopping list': ref['shop'] == o['shop'],
                         'meal plan days in common': len(set(ref['plan']) & set(o['plan'])) / max(1, len(ref['plan']))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'part6_graph_on_off.csv', index=False)
    cols = ['recipes in table', 'recipes with a swap', 'swap changed', 'mean |match change|', 'table top-10 overlap',
            'table kendall tau', 'same best ingredient', 'best top-5 overlap', 'same shopping list',
            'meal plan days in common']
    print("  compared with the graph off (Gemini scores only, no taste), mean over pantries:")
    print(df.groupby('variant', sort=False)[cols].mean().round(3).T.to_string())
    return df


# ============================================================================================
# Part 7: node2vec hyperparameters, stability vs accuracy vs training time
# ============================================================================================

N2V_GRID = {             # each one changes the old app setting (10 walks per node; the app now uses 160, the best here)
    'current (10 walks, 5 epochs)': {'num_walks': 10},
    '40 walks per node': {'num_walks': 40},
    '20 epochs': {'num_walks': 10, 'epochs': 20},
    'window 10': {'num_walks': 10, 'window': 10},
    '128 dimensions': {'num_walks': 10, 'dimensions': 128},
    '40 walks + 20 epochs': {'num_walks': 40, 'epochs': 20},
    '80 walks per node': {'num_walks': 80},
    '160 walks per node': {'num_walks': 160},
}


def top10_neighbours(emb, nodes):
    """For every node in nodes, the set of its 10 nearest nodes in nodes (cosine)"""
    V = emb['vectors'][[emb['index'][n] for n in nodes]]
    S = V @ V.T
    np.fill_diagonal(S, -np.inf)
    return [set(row) for row in np.argpartition(-S, 10, axis=1)[:, :10]]


def part7(recipes, seeds, trials, grid=None):
    grid = grid or N2V_GRID
    print(f"\n=== Part 7: node2vec hyperparameters ({len(grid)} settings x seeds {seeds}) ===")
    by_id = {r['recipe_id']: r for r in recipes}
    masked, test = masked_split(recipes)
    base_m, base = R.build_graph_context(masked, method='ppr'), R.build_graph_context(recipes, method='ppr')
    candidates = sorted(test)
    cand_nodes = [('R', c) for c in candidates]
    queries = [(label, value, liked) for label in ['area', 'category']
               for value, liked in taste_queries(recipes, test, label, trials)]
    recipe_nodes = [('R', r['recipe_id']) for r in recipes]
    like_rng = random.Random(SEED)
    like_sets = [like_rng.sample([r['recipe_id'] for r in recipes], 3) for _ in range(20)]
    rows = []
    for name, params in grid.items():
        quality, tops, neigh, times = defaultdict(list), {}, {}, []
        for s in seeds:
            ctx = R.with_method(R.add_node2vec(dict(base_m), seed=s, **params), 'node2vec')
            times.append(ctx['n2v']['train_s'])
            for label, value, liked in queries:
                raw = R.taste_raw(ctx, {('R', x): 1.0 for x in liked}, 'node2vec')
                m = ranking_metrics([raw[n] for n in cand_nodes], [by_id[c][label] == value for c in candidates])
                quality[label, 'NDCG@10'].append(m['NDCG@10'])
                quality[label, 'AUC'].append(m['AUC'])
            full = R.with_method(R.add_node2vec(dict(base), seed=s, **params), 'node2vec')
            tops[s] = []
            for liked in like_sets:
                t = R.taste_scores(full, liked)
                tops[s].append(set(sorted((i for i in t if i not in liked), key=lambda i: -t[i])[:10]))
            neigh[s] = top10_neighbours(full['n2v'], recipe_nodes)
        pairs = [(a, b) for k, a in enumerate(seeds) for b in seeds[k + 1:]]
        rows.append({'setting': name,
                     'taste top-10 kept': np.mean([len(x & y) / 10 for a, b in pairs for x, y in zip(tops[a], tops[b])]),
                     'recipe neighbours kept': np.mean([len(x & y) / 10 for a, b in pairs
                                                        for x, y in zip(neigh[a], neigh[b])]),
                     'area NDCG@10': np.mean(quality['area', 'NDCG@10']), 'area AUC': np.mean(quality['area', 'AUC']),
                     'category NDCG@10': np.mean(quality['category', 'NDCG@10']),
                     'category AUC': np.mean(quality['category', 'AUC']),
                     'train s': np.median(times)})
        print(f"  {name}: done ({np.median(times):.1f} s per training)")
    df = pd.DataFrame(rows).set_index('setting')
    df.to_csv(OUT / 'part7_n2v_hyperparameters.csv')
    print("  stability = share of the top 10 that stays the same with another training seed (1 = identical)")
    print(df.round(3).to_string())
    return df


def kendall_tau(a, b):
    """Kendall tau between two rankings, over the items they share (nan if fewer than 2)"""
    from scipy.stats import kendalltau
    pos_b = {x: k for k, x in enumerate(b)}
    shared = [x for x in a if x in pos_b]
    if len(shared) < 2:
        return np.nan
    return float(kendalltau(range(len(shared)), [pos_b[x] for x in shared]).statistic)


# ============================================================================================

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', nargs='+', type=int, default=[1, 2, 3, 5, 6])   # 7 is opt-in (slow)
    ap.add_argument('--quick', action='store_true', help='few pantries and small sizes, to check it runs')
    ap.add_argument('--no-subs', action='store_true', help='Parts 1 and 3 with substitutes off')
    ap.add_argument('--neo4j', action='store_true', help='needed for part 4 (Aura instance must be running)')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    use_subs = not args.no_subs
    recipes = load_recipes_parquet()
    pantries = sample_pantries(recipes, per_size=1 if args.quick else 6)
    print(f"{len(recipes)} recipes, {n_edges(recipes)} recipe-ingredient edges "
          f"({sum(i['required'] for r in recipes for i in r['ingredients'])} required, importance >= "
          f"{R.DEFAULT_IMPORTANCE}), pantry sizes {sorted({len(p) for p in pantries})}")

    if 1 in args.parts:
        part1(recipes, pantries, use_subs, repeats=3 if args.quick else 10)
    if 2 in args.parts:
        with substitute_context(on=True):
            part2(recipes, pantries[:2] if args.quick else pantries[::2])
    if 3 in args.parts:
        sizes = [1_000, 3_000] if args.quick else [1_000, 3_000, 10_000, 30_000, 100_000]
        part3(recipes, sizes, n_pantries=3 if args.quick else 6, use_subs=use_subs, budget_s=5 if args.quick else 20)
    if 4 in args.parts:
        if not args.neo4j:
            print("\nPart 4 needs --neo4j (and the Aura instance running)")
        else:
            part4(recipes, pantries, repeats=3)
    if 5 in args.parts:
        part5(recipes, pantries[:3] if args.quick else pantries[::2], seeds=[42] if args.quick else [42, 43, 44],
              trials=3 if args.quick else 10)
    if 6 in args.parts:
        with substitute_context(on=True):
            part6(recipes, pantries[:3] if args.quick else pantries[::2])
    if 7 in args.parts:
        part7(recipes, seeds=[42, 43] if args.quick else [42, 43, 44], trials=2 if args.quick else 10,
              grid=dict(list(N2V_GRID.items())[:2]) if args.quick else None)
