"""node2vec embeddings of the recipe graph (the alternative to Personalized PageRank + Louvain).

node2vec (Grover & Leskovec, 2016) = biased second-order random walks + skip-gram (word2vec).
Each node gets a vector; nodes that appear close to each other in the walks get similar vectors.

    walks      -> node2vec_walks: weighted walks, the next step depends on the previous node:
                  back to the previous node     x 1/p
                  to a neighbour of it          x 1
                  further away                  x 1/q
                  (times the edge weight, so an important ingredient is followed more often)
    vectors    -> train_node2vec: skip-gram with negative sampling (gensim Word2Vec) over the walks
    clusters   -> embedding_communities: k-means over the vectors (replaces Louvain)

Note on this graph: it is bipartite (recipes on one side; ingredients, categories and areas on the other).
Two nodes two steps apart are never neighbours, so the "x 1" case never happens and p, q only set how
often a walk goes back versus forward: q < 1 walks further (cuisine-level similarity, homophily),
q > 1 stays around the start (nodes with the same neighbours, structural roles such as butter / lard).

Reproducible: the walks use random.Random(seed), word2vec runs with one worker and a stable hash.
"""
import bisect
import random
import time
import zlib

import numpy as np

N2V_DEFAULTS = {
    'dimensions': 64,
    'walk_length': 30,
    'num_walks': 10,
    'p': 1.0,
    'q': 0.5,
    'window': 5,
    'epochs': 5,
    'negative': 5,
}


def _stable_hash(text):
    """word2vec seeds each vector with hash(word); Python's str hash changes between processes"""
    return zlib.crc32(str(text).encode())


def node2vec_walks(G, num_walks=10, walk_length=30, p=1.0, q=1.0, weight='weight', seed=42):
    """num_walks walks of walk_length nodes from every node, as lists of node indices.
    Second-order step by rejection sampling: draw a neighbour by edge weight, keep it with
    probability bias / max_bias. Exact node2vec distribution, no per-edge alias tables."""
    rng = random.Random(seed)
    nodes = list(G)
    index = {n: k for k, n in enumerate(nodes)}
    neighbours, cumulative, neighbour_sets = [], [], []
    for n in nodes:
        nbrs = list(G[n])
        weights = np.array([G[n][m].get(weight, 1.0) for m in nbrs], dtype=float)
        neighbours.append([index[m] for m in nbrs])
        cumulative.append(np.cumsum(weights).tolist())
        neighbour_sets.append({index[m] for m in nbrs})

    def draw(k):
        cum = cumulative[k]
        return neighbours[k][bisect.bisect_right(cum, rng.random() * cum[-1])]

    back, forward = 1.0 / p, 1.0 / q
    top = max(back, 1.0, forward)
    walks = []
    for _ in range(num_walks):
        starts = list(range(len(nodes)))
        rng.shuffle(starts)
        for start in starts:
            if not neighbours[start]:
                walks.append([start])
                continue
            walk = [start, draw(start)]
            while len(walk) < walk_length:
                prev, cur = walk[-2], walk[-1]
                while True:
                    x = draw(cur)
                    bias = back if x == prev else (1.0 if x in neighbour_sets[prev] else forward)
                    if rng.random() * top < bias:
                        break
                walk.append(x)
            walks.append(walk)
    return nodes, walks


def train_node2vec(G, seed=42, **params):
    """Trains node2vec on G (a NetworkX graph with 'weight' on the edges).
    Returns {'nodes', 'index' (node -> row), 'vectors' (unit length, one row per node), 'params', 'train_s'}"""
    from gensim.models import Word2Vec      # imported here: only needed when node2vec is used

    params = N2V_DEFAULTS | params
    t = time.perf_counter()
    nodes, walks = node2vec_walks(G, params['num_walks'], params['walk_length'], params['p'], params['q'],
                                  seed=seed)
    walk_s = time.perf_counter() - t
    model = Word2Vec([[str(k) for k in walk] for walk in walks], vector_size=params['dimensions'],
                     window=params['window'], min_count=0, sg=1, negative=params['negative'],
                     epochs=params['epochs'], workers=1, seed=seed, hashfxn=_stable_hash)
    vectors = np.vstack([model.wv[str(k)] for k in range(len(nodes))]).astype(float)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    return {'nodes': nodes, 'index': {n: k for k, n in enumerate(nodes)}, 'vectors': vectors,
            'params': params | {'seed': seed}, 'walk_s': walk_s, 'train_s': time.perf_counter() - t}


def embedding_communities(emb, n_clusters, seed=42):
    """k-means over the (unit) vectors: node -> cluster id. The counterpart of the Louvain communities"""
    from sklearn.cluster import KMeans

    labels = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed).fit_predict(emb['vectors'])
    return {node: int(label) for node, label in zip(emb['nodes'], labels)}


def vector(emb, node):
    """The unit vector of a node, or None if the node is not in the graph (staples)"""
    k = emb['index'].get(node)
    return None if k is None else emb['vectors'][k]


def cosine_to(emb, target, nodes):
    """Cosine between target (any vector) and each node in nodes; NaN for nodes not in the graph"""
    norm = np.linalg.norm(target)
    out = np.full(len(nodes), np.nan)
    if norm == 0:
        return out
    rows = [emb['index'].get(n) for n in nodes]
    known = [i for i, r in enumerate(rows) if r is not None]
    if known:
        out[known] = emb['vectors'][[rows[i] for i in known]] @ (target / norm)
    return out
