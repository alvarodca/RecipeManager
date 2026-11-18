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

Disk cache (load_cached / save_cached): training takes a few seconds, so the vectors and the k-means clusters
can be saved to a file named after a hash of the graph (edges and weights), the settings and the seed.
Same graph + settings + seed -> same file, so a restart loads it instead of training again.
"""
import bisect
import hashlib
import json
import os
import random
import time
import zlib
from pathlib import Path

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


CACHE_VERSION = 1      # change it when the walks or the training change, so old files are not used


def cache_file(cache_dir, G, seed, params, n_clusters):
    """The cache file for this graph, settings, seed and number of clusters"""
    h = hashlib.sha1(json.dumps({'version': CACHE_VERSION, 'params': N2V_DEFAULTS | params, 'seed': seed,
                                 'clusters': n_clusters}, sort_keys=True).encode())
    for edge in sorted((*sorted((repr(u), repr(v))), round(float(w), 6)) for u, v, w in G.edges(data='weight', default=1.0)):
        h.update(repr(edge).encode())
    return Path(cache_dir) / f"node2vec_{h.hexdigest()[:20]}.npz"


def load_cached(cache_dir, G, seed, params, n_clusters):
    """(embeddings, node -> cluster) from the cache, or (None, None) if there is no usable file"""
    path = cache_file(cache_dir, G, seed, params, n_clusters)
    if not path.exists():
        return None, None
    try:
        t = time.perf_counter()
        with np.load(path, allow_pickle=False) as data:
            nodes = [tuple(n) for n in json.loads(str(data['nodes']))]
            vectors, labels = data['vectors'], data['labels']
        if len(nodes) != G.number_of_nodes() or not all(n in G for n in nodes):
            return None, None
        emb = {'nodes': nodes, 'index': {n: k for k, n in enumerate(nodes)}, 'vectors': vectors,
               'params': N2V_DEFAULTS | params | {'seed': seed}, 'walk_s': 0.0, 'train_s': 0.0,
               'cached': True, 'load_s': time.perf_counter() - t}
        return emb, {n: int(c) for n, c in zip(nodes, labels)}
    except Exception:                  # damaged or old file: train again and overwrite it
        return None, None


def save_cached(cache_dir, G, seed, params, n_clusters, emb, node_to_comm):
    """Writes the embeddings and clusters (to a temporary file first, so a reader never sees half a file)"""
    path = cache_file(cache_dir, G, seed, params, n_clusters)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, vectors=emb['vectors'], nodes=np.array(json.dumps(emb['nodes'])),
                            labels=np.array([node_to_comm[n] for n in emb['nodes']]))
    os.replace(tmp, path)
    return path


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
