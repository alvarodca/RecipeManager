import os
from collections import Counter

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

ASSUMED_PANTRY = {'salt', 'black pepper', 'oil', 'water', 'ice'}
PAGE_SIZE = 1000   # Supabase returns at most 1000 rows per request


@st.cache_data
def load_table(name, order_by):
    client = create_client(os.environ['SUPABASE_URL'], os.environ['SUPABASE_KEY'])
    rows, start = [], 0
    while True:
        query = client.table(name).select('*')
        for col in order_by:
            query = query.order(col)
        batch = query.range(start, start + PAGE_SIZE - 1).execute().data
        rows += batch
        if len(batch) < PAGE_SIZE:
            return pd.DataFrame(rows)
        start += PAGE_SIZE


recipes = load_table('recipes', ['recipe_id'])
edges = load_table('recipe_ingredient_edges', ['recipe_id', 'standardized_ingredient'])

# same cleaning as the notebook: drop staples, then recipes with 2 or fewer ingredients
edges = edges[~edges['standardized_ingredient'].isin(ASSUMED_PANTRY)]
recipe_ingredients = edges.groupby('recipe_id')['standardized_ingredient'].apply(set)
recipe_ingredients = recipe_ingredients[recipe_ingredients.apply(len) > 2]
recipe_name = recipes.set_index('recipe_id')['name']


def recommend(pantry, max_missing=2):
    rows = []
    for recipe_id, needed in recipe_ingredients.items():
        have = needed & pantry
        missing = needed - pantry
        if have and len(missing) <= max_missing:
            rows.append({
                'recipe': recipe_name[recipe_id],
                'have': f"{len(have)} of {len(needed)}",
                'missing': ', '.join(sorted(missing)),
                'n_missing': len(missing),
                'score': len(have) / len(needed),
            })

    ranked = pd.DataFrame(rows, columns=['recipe', 'have', 'missing', 'n_missing', 'score'])
    ranked = ranked.sort_values(['n_missing', 'score'], ascending=[True, False]).reset_index(drop=True)

    one_away = Counter(r['missing'] for _, r in ranked.iterrows() if r['n_missing'] == 1)
    return ranked, one_away.most_common(3)


st.title("RecipeManager")
st.caption("I have x ingredients, what can I make with them?")

all_ingredients = sorted(set().union(*recipe_ingredients))
pantry = st.multiselect("What ingredients do you have?", all_ingredients)

if pantry:
    ranked, buy_one_more = recommend(set(pantry))

    if buy_one_more:
        ingredient, n = buy_one_more[0]
        st.metric("Buy one more ingredient", ingredient, f"completes {n} more recipes")

    st.subheader(f"{len(ranked)} recipes you can (almost) make")
    st.dataframe(ranked.drop(columns='n_missing'), hide_index=True,
                 column_config={'score': st.column_config.ProgressColumn('match', min_value=0, max_value=1)})
else:
    st.info("Pick some ingredients to see recipes.")

st.subheader("Most common ingredients")
st.bar_chart(edges['standardized_ingredient'].value_counts().head(15), horizontal=True)
