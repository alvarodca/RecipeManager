"""
node2vec: a vector for every node of the recipe graph. The app uses them for taste.

node2vec (Grover & Leskovec, 2016) works in two steps:
  1. Random walks over the graph. Each step follows an edge with a probability proportional to its weight,
     multiplied by 1/p to go back to the previous node and by 1/q to go further away.
  2. word2vec (skip-gram) over the walks, as if they were sentences: nodes that often appear close
     together in the walks get similar vectors.

Our graph is bipartite (recipes on one side; ingredients, categories and areas on the other), so p and q only
decide how often a walk goes back. q = 0.5 makes the walks go further, so recipes of the same cuisine end up close.

Training takes about a minute, so the vectors are stored in a CSV file and the app only reads them.
The same seed gives the same vectors: the walks use random.Random(seed) and word2vec runs on one worker.
"""
import bisect
import json
import random
import zlib

import numpy as np
import pandas as pd

SETTINGS = {
    'dimensions': 64,
    'walk_length': 30,
    'num_walks': 160,   # walks per node, more walks gave more stable vectors
    'p': 1.0,
    'q': 0.5,
    'window': 5,
    'epochs': 5,
    'negative': 5,
}
SEED = 42


def random_walks(G, num_walks, walk_length, p, q, seed=SEED):
    """num_walks walks of walk_length nodes from every node. Each walk is a list of node positions in list(G)."""
    rng = random.Random(seed)
    nodes = list(G)
    position = {node: k for k, node in enumerate(nodes)}
    neighbours = [[position[m] for m in G[n]] for n in nodes]
    neighbour_sets = [set(nbrs) for nbrs in neighbours]
    cumulative_weights = [np.cumsum([G[n][m]['weight'] for m in G[n]]).tolist() for n in nodes]

    def weighted_neighbour(k):
        """A neighbour of node k, chosen with a probability proportional to the edge weight"""
        weights = cumulative_weights[k]
        return neighbours[k][bisect.bisect_right(weights, rng.random() * weights[-1])]

    back, forward = 1.0 / p, 1.0 / q
    highest = max(back, 1.0, forward)

    def next_step(previous, current):
        """Draws neighbours by weight and keeps one with probability bias / highest, where bias is
        1/p to go back, 1 to a neighbour of the previous node and 1/q to go further away"""
        while True:
            candidate = weighted_neighbour(current)
            if candidate == previous:
                bias = back
            elif candidate in neighbour_sets[previous]:
                bias = 1.0
            else:
                bias = forward
            if rng.random() * highest < bias:
                return candidate

    walks = []
    for _ in range(num_walks):
        starts = list(range(len(nodes)))
        rng.shuffle(starts)
        for start in starts:
            walk = [start, weighted_neighbour(start)]
            while len(walk) < walk_length:
                walk.append(next_step(walk[-2], walk[-1]))
            walks.append(walk)
    return walks


def stable_hash(text):
    """word2vec starts each vector from hash(word), and Python's own hash changes every run"""
    return zlib.crc32(str(text).encode())


def train_node2vec(G, seed=SEED, **changes):
    """Trains node2vec on G and returns {node: vector of length 1}.
    changes overrides SETTINGS, for example num_walks=10."""
    from gensim.models import Word2Vec   # only needed to train: the app reads the stored vectors

    s = SETTINGS | changes
    walks = random_walks(G, s['num_walks'], s['walk_length'], s['p'], s['q'], seed)
    sentences = [[str(k) for k in walk] for walk in walks]
    model = Word2Vec(sentences, vector_size=s['dimensions'], window=s['window'], negative=s['negative'],
                     epochs=s['epochs'], sg=1, min_count=0, workers=1, seed=seed, hashfxn=stable_hash)

    vectors = {}
    for k, node in enumerate(G):
        vector = model.wv[str(k)].astype(float)
        vectors[node] = vector / np.linalg.norm(vector)
    return vectors


def graph_summary(G):
    """A few numbers that change when the recipes change, to check that stored vectors belong to this graph"""
    return {'nodes': G.number_of_nodes(), 'edges': G.number_of_edges(),
            'total_weight': round(G.size(weight='weight'), 4)}


def save_vectors(vectors, G, path):
    """Writes one row per node: kind (R, I, C or A), name, d0 ... d63.
    The first line is a comment with the settings and the graph, which load_vectors checks."""
    header = {'settings': SETTINGS, 'seed': SEED, 'graph': graph_summary(G)}
    rows = [[kind, name, *vector] for (kind, name), vector in vectors.items()]
    columns = ['kind', 'name'] + [f'd{k}' for k in range(SETTINGS['dimensions'])]
    with open(path, 'w', encoding='utf-8', newline='') as f:
        f.write('# ' + json.dumps(header) + '\n')
        pd.DataFrame(rows, columns=columns).to_csv(f, index=False, float_format='%.17g')


def load_vectors(G, path):
    """The stored vectors as {node: vector}, or None if there is no file or it was made for other recipes or settings"""
    if not path.exists():
        return None
    with open(path, encoding='utf-8') as f:
        header = json.loads(f.readline().lstrip('# '))
        table = pd.read_csv(f, dtype={'name': str}, keep_default_na=False, float_precision='round_trip')
    if header != {'settings': SETTINGS, 'seed': SEED, 'graph': graph_summary(G)}:
        return None

    values = table.drop(columns=['kind', 'name']).to_numpy(dtype=float)
    vectors = {}
    for kind, name, vector in zip(table['kind'], table['name'], values):
        if kind == 'R':
            name = int(name)   # recipes are stored by their id
        vectors[(kind, name)] = vector
    if set(vectors) != set(G):
        return None
    return vectors
