"""Task A demo: what can I cook, and what should I buy next?

Run with: streamlit run app2.py
"""
import pandas as pd
import streamlit as st

from database.recommend import (STRICTNESS, best_next_ingredients, build_graph_context,
                                count_cookable, get_driver, list_ingredients, load_recipes,
                                rank_recipes, recipe_details, shopping_list, taste_scores)


@st.cache_resource
def connect():
    return get_driver()

@st.cache_resource
def cached_graph_context(min_importance):
    return build_graph_context(cached_recipes(min_importance))

@st.cache_data
def cached_recipes(min_importance):
    return load_recipes(connect(), min_importance)


@st.cache_data
def cached_ingredients():
    return list_ingredients(connect())


def add_to_pantry(ingredient):
    st.session_state.pantry = st.session_state.pantry + [ingredient]


driver = connect()

# ---------- Settings ----------
with st.sidebar:
    st.header("Settings")
    strictness = st.radio("Which ingredients must you have?", list(STRICTNESS), index=1,
                          help="Based on how important each ingredient is to its recipe (0 to 1)")
    use_subs = st.toggle("Allow substitutes", value=True, help="For example lard instead of butter")
    max_missing = st.slider("Show recipes missing up to", 0, 3, 2)

    all_recipes = cached_recipes(STRICTNESS[strictness])
    sub_context = cached_graph_context(STRICTNESS[strictness])
    types = sorted({r["macro_category"] for r in all_recipes if r["macro_category"]})
    chosen_types = st.multiselect("Recipe types", types, placeholder="All types")

    recipe_ids = {r["recipe"]: r["recipe_id"] for r in all_recipes}
    liked = st.multiselect("Recipes you like", list(recipe_ids), placeholder="Optional",
                           help="Recipes close to these rank higher and count more when choosing what to buy")
    taste = taste_scores(sub_context, [recipe_ids[name] for name in liked])

recipes = [r for r in all_recipes if not chosen_types or r["macro_category"] in chosen_types]

# ---------- Pantry ----------
st.title("What can I cook?")
st.caption("Salt, black pepper, oil, water and ice are assumed to be in your pantry.")

if "pantry" not in st.session_state:
    st.session_state.pantry = []
pantry = st.multiselect("Your ingredients", cached_ingredients(), key="pantry")

if not pantry:
    st.info("Pick some ingredients to start.")
    st.stop()

# ---------- What to buy ----------
best = best_next_ingredients(recipes, pantry, use_subs, top_n=5, taste=taste, sub_context=sub_context)
steps = shopping_list(recipes, pantry, use_subs, k=3, taste=taste, sub_context=sub_context)

col1, col2 = st.columns(2)
col1.metric("Recipes you can cook now", count_cookable(recipes, pantry, use_subs))
if steps:
    col2.metric("After buying 3 more ingredients", steps[-1]["cookable_total"],
                f"+{steps[-1]['cookable_total'] - count_cookable(recipes, pantry, use_subs)}")

st.subheader("Best ingredient to buy")
if best:
    top = best[0]
    if top["completes"] > 0:
        st.write(f"Buy **{top['ingredient']}** to complete **{top['completes']}** recipes. "
                 f"It is the only thing missing from each of them:")
        st.write(", ".join(top["unlocked"]))
    else:
        st.write(f"Buy **{top['ingredient']}**. It does not complete a recipe on its own, "
                 f"but it leaves **{top['nearly']}** recipes one ingredient away.")
    st.button(f"Add {top['ingredient']} to my pantry", on_click=add_to_pantry, args=[top["ingredient"]])

    with st.expander("Other good options"):
        st.dataframe(pd.DataFrame(best)[["ingredient", "value", "completes", "nearly"]], hide_index=True,
                     column_config={"value": st.column_config.Column(
                                        "value", help="What the ranking uses: the recipes it unlocks, weighted by "
                                                      "size, how close they are to your likes and variety"),
                                    "completes": "recipes completed",
                                    "nearly": st.column_config.Column("recipes 1 step away",
                                                                      help="Recipes left missing only one ingredient")})
else:
    st.write("No ingredient brings a new recipe within reach.")

st.subheader("Shopping list (top 3)")
if steps:
    st.dataframe(pd.DataFrame(steps)[["step", "ingredient", "completes", "cookable_total"]], hide_index=True,
                 column_config={"completes": "new recipes", "cookable_total": "recipes you can cook"})
    st.caption("Greedy: each step buys the best ingredient given what you already have.")
else:
    st.write("Nothing to suggest.")

# ---------- What to cook ----------
ranked = rank_recipes(recipes, pantry, use_subs, max_missing, sub_context=sub_context, taste=taste)
st.subheader(f"{len(ranked)} recipes you can cook or almost cook")
if not ranked:
    st.write("No recipes match. Try adding ingredients, allowing substitutes or a less strict setting.")
    st.stop()

table = pd.DataFrame(ranked)
table["missing"] = table["missing"].str.join(", ")
table["swaps"] = table["swaps"].str.join(", ")
columns = ["recipe", "type", "match"] + (["taste"] if taste else []) + ["missing", "swaps"]
st.dataframe(table[columns], hide_index=True,
             column_config={"match": st.column_config.ProgressColumn(
                                "match", min_value=0, max_value=1,
                                help="Share of the recipe you have, weighted by ingredient importance"),
                            "taste": st.column_config.ProgressColumn(
                                "taste", min_value=0, max_value=1, help="How close it is to the recipes you like")})

# ---------- Recipe details ----------
st.subheader("Recipe details")
row = st.selectbox("Recipe", ranked, format_func=lambda r: r["recipe"])
info, ingredients = recipe_details(driver, row["recipe_id"])

status = {name: "✅ have" for name in row["have"]}
status |= {
    swap.split(" instead of ")[1].rsplit(" (", 1)[0]: f"🔁 use {swap.split(' instead of ')[0]}"
    for swap in row["swaps"]
}
status |= {name: "❌ missing" for name in row["missing"]}

details = pd.DataFrame(ingredients)
details["status"] = [status.get(i, "staple" if s else "✅ have (optional)" if i in pantry else "optional")
                     for i, s in zip(details["ingredient"], details["is_staple"])]
details["amount"] = [f"{q:g} {u}" if pd.notna(q) else u.replace("_", " ")
                     for q, u in zip(details["quantity"], details["unit"])]

st.write(f"**{info['name']}** · {info['category']}" + (f" · {info['area']}" if info["area"] else ""))
st.dataframe(details[["ingredient", "amount", "importance", "status"]], hide_index=True)
with st.expander("Instructions"):
    st.write(info["instructions"])
    if info["source_url"]:
        st.write(f"[Original recipe]({info['source_url']})")
