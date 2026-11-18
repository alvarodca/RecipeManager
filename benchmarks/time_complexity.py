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
Part 3  Scaling: Part 1 on synthetic datasets with 1k to 100k recipes
Part 4  (--neo4j) Cypher: scan every recipe vs start from the pantry nodes, timed on the server

Usage (from the project root):
    python benchmarks/time_complexity.py                  # parts 1-3
    python benchmarks/time_complexity.py --parts 1 2      # only some parts
    python benchmarks/time_complexity.py --quick          # small smoke test
    python benchmarks/time_complexity.py --parts 4 --neo4j
Results: benchmarks/results/*.csv and *.png (results/before_fix/ = run before the three fixes)
"""
import argparse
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
    base = R.build_graph_context(recipes)                 # graph + Louvain + precompute_ppr (the app today)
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

    df = pd.DataFrame([
        {'variant': 'on demand (before)', 'startup_s': build_s - pre_s, 'first_page_s': statistics.median(cold_s),
         'first_page_max_s': max(cold_s), 'later_pages_s': on_demand_warm_ms / 1000,
         'pagerank_runs_first_page': statistics.median(cold_runs), 'identical': True},
        {'variant': 'precomputed (now)', 'startup_s': build_s, 'first_page_s': statistics.median(now_s),
         'first_page_max_s': max(now_s), 'later_pages_s': now_warm_ms / 1000,
         'pagerank_runs_first_page': 0, 'identical': same},
        {'variant': 'no graph context', 'startup_s': 0.0, 'first_page_s': plain_ms / 1000,
         'first_page_max_s': np.nan, 'later_pages_s': plain_ms / 1000, 'pagerank_runs_first_page': 0,
         'identical': False},
    ])
    df.to_csv(OUT / 'part2_pagerank.csv', index=False)
    print(df.round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(df['variant'], df['first_page_s'], color=['#c0392b', '#27ae60', '#7f8c8d'])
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

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', nargs='+', type=int, default=[1, 2, 3])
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
        part2(recipes, pantries[:2] if args.quick else pantries[::2])
    if 3 in args.parts:
        sizes = [1_000, 3_000] if args.quick else [1_000, 3_000, 10_000, 30_000, 100_000]
        part3(recipes, sizes, n_pantries=3 if args.quick else 6, use_subs=use_subs, budget_s=5 if args.quick else 20)
    if 4 in args.parts:
        if not args.neo4j:
            print("\nPart 4 needs --neo4j (and the Aura instance running)")
        else:
            part4(recipes, pantries, repeats=3)
