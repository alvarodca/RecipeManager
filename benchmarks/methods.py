"""The three ways of finding recipes close to the ones a user likes, used by both notebooks.

Each method takes the ids of the liked recipes and gives every recipe a score (higher = closer):
  - TF-IDF:   compares the ingredients only, no graph
  - PageRank: personalized PageRank on the recipe graph, restarting at the liked recipes
  - node2vec: cosine between the node2vec vectors of the recipes (what the app uses)
"""
import sys
from pathlib import Path

import networkx as nx
from sklearn.feature_extraction.text import TfidfTransformer
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))   # so the project code can be imported

from database.embeddings import load_vectors, train_node2vec  # noqa: E402
from database.recommend import (N2V_FILE, build_graph, get_driver, load_recipes,  # noqa: E402
                                node2vec_closeness)

METHODS = ['node2vec', 'PageRank', 'TF-IDF']
COLORS = {'node2vec': '#2a78d6', 'PageRank': '#eb6834', 'TF-IDF': '#1baf7a', 'random': '#a3a29b'}
TEXT = '#52514e'
GRID = '#e5e4df'


def load_data():
    """The recipes from Neo4j, the same ones the app uses"""
    driver = get_driver()
    recipes = load_recipes(driver)
    driver.close()
    return recipes


def tfidf_matrix(recipes):
    """One row per recipe and one column per ingredient. The term frequency is the ingredient's importance,
    and ingredients found in many recipes (onion, garlic) weigh less. Every row has length 1."""
    rows = [(r['recipe_id'], i['name'], i['importance']) for r in recipes for i in r['ingredients']]
    table = pd.DataFrame(rows, columns=['recipe', 'ingredient', 'importance'])
    table = table.pivot_table(index='recipe', columns='ingredient', values='importance', fill_value=0)
    weights = TfidfTransformer().fit_transform(table.to_numpy())
    return pd.DataFrame(weights.toarray(), index=table.index)


def tfidf_scores(tfidf, liked_ids):
    """Similarity of every recipe to the average TF-IDF row of the liked recipes"""
    average = tfidf.loc[liked_ids].mean()
    return (tfidf @ average).to_dict()


def pagerank_scores(G, liked_ids):
    """Personalized PageRank: random walks on the graph that jump back to a liked recipe 15% of the time.
    Recipes the walks visit often are close to the liked ones."""
    restart = {('R', recipe_id): 1 for recipe_id in liked_ids}
    ranks = nx.pagerank(G, personalization=restart, weight='weight')
    return {node[1]: rank for node, rank in ranks.items() if node[0] == 'R'}


def tidy(ax):
    """Light horizontal grid, no box around the plot"""
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(GRID)
    ax.tick_params(colors=TEXT)
    ax.grid(axis='y', color=GRID)
    ax.set_axisbelow(True)
