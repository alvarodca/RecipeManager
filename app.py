"""What can I cook, what should I buy next, and what do I eat this week?

Five pages in the top bar, one per question:
  Cook Now      -> recipe cards, then one recipe in detail 
  Shop Smarter  -> best ingredient to buy and the 3-item shopping list
  Meal Plan     -> 5-day meal plan
  Liked Recipes -> the recipes saved in this browser
  How It Works  -> cuisine profile of the pantry and the effect of the importance weights, importance graph

Run with: streamlit run app.py
"""
import base64
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from database.recommend import (GRAPH_METHOD, GRAPH_METHODS, N2V_CACHE_DIR, STRICTNESS, with_strictness, best_next_ingredients, build_graph_context,
                                count_cookable, get_driver, list_ingredients, load_recipes,score_recipe,
                                meal_plan, rank_recipes, recipe_details, shopping_list, taste_scores)


################### CONSTANTS ###############

# The radio keeps the STRICTNESS keys. Only the text the user sees changes.
STRICTNESS_LABELS = {
    "Every ingredient": "I need everything",
    "Skip optional extras": "I'll skip garnishes",
    "Main ingredients only": "Just the core ingredients",
}

# Automatically adds certain elements
STARTER_PANTRIES = {
    "🧁 Baking & dessert": ["egg", "flour", "milk", "butter", "sugar", "baking powder", "vanilla", "cinnamon", "cream"],
    "🏠 Everyday Foods": ["egg", "milk", "butter", "bread", "cheese", "onion", "garlic", "tomato", "rice", "potato"],
    "🫒 Mediterranean": ["tomato", "garlic", "onion", "lemon", "parsley", "potato", "bell pepper", "cumin"],
    "🍳 Breakfast": ["egg", "milk", "butter", "bread", "bacon", "cheese"],
    "🍲 Soup": ["onion", "carrot", "potato", "chicken stock", "garlic", "thyme", "bay leaf"],
    "🌱 Plant-based": ["chickpea", "lentil", "mushroom", "tomato", "onion", "garlic", "spinach", "cumin", "lemon", "rice"],
}

# Colours of an ingredient's state, and the importance levels shown in the recipe details
COLORS = {"have": "#0ca30c", "swap": "#fab219", "missing": "#d03b3b", "optional": "#a39e93"}
ACCENT, TEXT, TRACK = "#2a4d8f", "#2b2b2b", "#e4ddd0"     # same as .streamlit/config.toml
TIERS = {"Essential": 0.85, "Important": 0.55, "Supporting": 0.25, "Optional": 0}    # minimum importance of each
STATUS_TEXT = {"have": "#0a7a0a", "swap": "#9a6400", "missing": "#b52f2f"}   # darker than COLORS, readable on the tint

################## CACHING AND DATABASE ########
# As streamlit re runs this file on every button click and widget change, we use cache resources to maintain database queries
# and graph computations

# Caching Neo4j driver
@st.cache_resource
def connect():
    return get_driver()

# NetworkX graph with Louvain and personalized page rank for caching
@st.cache_resource(show_spinner="Building the recipe graph (node2vec trains once, then loads from disk)...")
def cached_graph_context( method=GRAPH_METHOD):
    return build_graph_context(cached_recipes(), method=method, cache_dir=N2V_CACHE_DIR)

# Obtains all recipes, ingredients and substitutes
@st.cache_data
def cached_recipes():
    return load_recipes(connect())

# Sorted list of ingredients
@st.cache_data
def cached_ingredients():
    return list_ingredients(connect())

# Obtains a recipe URL's and includes smaller and faster loaded images
@st.cache_data
def thumbnails():
    """TheMealDB picture URLs, stored on the recipes. recipe_id is their meal id."""
    path = Path(__file__).resolve().parent / "data" / "datasets/recipes_canonical.parquet"
    table = pd.read_parquet(path, columns=["recipe_id", "thumbnail"])
    return dict(zip(table["recipe_id"].astype(int), table["thumbnail"]))


#################### UI STATE AND  NAVIGATION HELPERS #######################################
def photo(recipe_id):
    url = thumbnails().get(int(recipe_id))
    if not isinstance(url, str) or not url:
        return None
    return url if url.endswith("/medium") else url + "/medium"

# Filters incoming ingredients against valid database ingredients
def set_pantry(items):
    """
    Starter buttons set the pantry and the URL together.
    Updating the URL here means the next run does not rewrite query params mid-script,
    which used to abort the first pantry click before the recipes were drawn.
    """
    known = set(cached_ingredients())
    st.session_state.pantry = [item for item in items if item in known]
    sync_pantry_url(st.session_state.pantry)

# Prevents rewriting queries when there is a refresh
def sync_pantry_url(pantry):
    """
    Keep ?p= in the address bar so a pantry survives refresh and can be shared.
    """
    if st.query_params.get_all("p") == pantry:
        return
    if pantry:
        st.query_params["p"] = pantry
    else:
        st.query_params.pop("p", None)

def unique_ids(ids):
    """
    First occurrence wins, as strings. The sidebar and the recipe button both edit this order.
    Avoids duplicates
    """
    return list(dict.fromkeys(map(str, ids)))

def toggle_like(recipe_id):
    """
    Handles when we like an item
    Same saved set as the sidebar. A click counts as loaded, so a late read cannot undo it.
    """
    rid = str(recipe_id)
    saved = unique_ids(st.session_state.get("liked_ids", []))
    st.session_state.liked_ids = (
        [i for i in saved if i != rid] if rid in saved else saved + [rid]
    )
    st.session_state.likes_ready = True

def select_dish(recipe, key="dish"):
  """
  Stores the chosen recipe name
  """
  st.session_state[key] = recipe
  st.session_state.scroll_to_dish = True

def open_from_plan(recipe):
    """
    The meal plan lives on another page, so show the recipe and go to Cook Now.
    """
    select_dish(recipe)
    st.switch_page(COOK_PAGE, query_params={"p": st.session_state.pantry})

def scroll_to_recipe():
    """
    After a card button, move the page down to the recipe details. Once only.
    """
    if not st.session_state.pop("scroll_to_dish", False):
        return
    st.iframe(
        """
        <script>
          const go = () => {
            const el = window.parent.document.getElementById("recipe-details");
            if (el) el.scrollIntoView({behavior: "smooth", block: "start"});
          };
          go();
          setTimeout(go, 400);
        </script>
        """,
        height=1,
        width="content",
        alt="Scroll to the recipe",
    )

# Following functions are for styling purposes
def as_image(svg):
    """Streamlit removes <svg> from HTML, so a drawing is embedded as an image"""
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" ', 1)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()

# Defines the dots inside the ingredient cards
def dot(state):
    return (f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;'
            f'background:{COLORS[state]};margin-right:6px"></span>')

# Appears in the card of recipes, food with its ingredients
def reason(row):
    """
    The lines of a card: what to buy, what to swap and how many ingredients can be left out
    Returns what we have to write in the multi-line status.
    """
    if len(row["missing"]) > 3:
        lines = [dot("missing") + f"{len(row['missing'])} ingredients to buy"]
    else:
        lines = [dot("missing") + f"buy {name}" for name in row["missing"]]
    earlier = row.get("bought_earlier", {})                       # ingredient -> day it was bought for
    swaps = [swap.rsplit(" (", 1)[0].split(" instead of ") for swap in row["swaps"]]   # [substitute, original]
    swapped_in = {sub for sub, _ in swaps}
    lines += [dot("have") + f"{name} from Day {day}" for name, day in earlier.items() if name not in swapped_in]

    # Groups subs in case two ingredients can be swapped by the same
    by_sub = {}
    for sub, original in swaps:
        by_sub.setdefault(sub, []).append(original)
    lines += [
        dot("swap") + sub + (f" from Day {earlier[sub]}" if sub in earlier else "") + f" instead of {', '.join(originals)}"
        for sub, originals in by_sub.items()
    ]
    if row["can_skip"]:
        lines.append(dot("optional") + f"{row['can_skip']} optional extra{'s' if row['can_skip'] > 1 else ''}")
    if not lines:
        count = len(row.get("have", []))
        lines.append(dot("have") + (f"all {count} ingredients" if count else "in your pantry"))
    
    return "<br>".join(lines)

# Recipes are contained inside the card
def day_status(row):
    """Green, yellow or red for a day of the meal plan: what is left to do before you can cook it"""
    if row["missing"]:
        return "missing", f"Buy {len(row['missing'])}"
    if row.get("bought_earlier"):
        return "swap", "Uses Day " + ", ".join(str(day) for day in sorted(set(row["bought_earlier"].values())))
    if row["swaps"]:
        return "swap", "Swap"
    return "have", "Ready"


def status_band(state, label, text):
    """The top of a meal plan card: the day on the left, the status on the right, on a tint of the status colour"""
    return (f'<div style="display:flex;justify-content:space-between;gap:8px;padding:6px 10px;margin-bottom:8px;'
            f'border-radius:8px;background:{COLORS[state]}2e;color:{STATUS_TEXT[state]};font-size:13px;font-weight:600">'
            f'<span>{label}</span><span>{text}</span></div>')

def week_summary(plan):
    """How many of the week's ingredients you already have, can swap or need to buy, as a number and a bar"""
    to_buy = {name for day in plan for name in day["missing"]}
    have = {name for day in plan for name in day["have"]} - to_buy
    swapped = {swap.split(" instead of ")[1].rsplit(" (", 1)[0] for day in plan for swap in day["swaps"]} - have - to_buy
    parts = [("have", len(have), "you have"), ("swap", len(swapped), "covered by a swap"), ("missing", len(to_buy), "to buy")]
    total = sum(count for _, count, _ in parts) or 1
    bar = "".join(f'<span style="width:{count / total:.1%};background:{COLORS[state]}"></span>' for state, count, _ in parts)
    legend = " &nbsp; ".join(dot(state) + f"{count} {text}" for state, count, text in parts)
    return f"""<div style="display:flex;align-items:center;gap:24px;flex-wrap:wrap;margin-bottom:8px">
        <div style="font-size:30px;font-weight:700">{len(have) + len(swapped)} / {total}
            <span style="font-size:14px;font-weight:400;opacity:.7">ingredients for the week</span></div>
        <div style="flex:1;min-width:240px">
            <div style="display:flex;height:12px;border-radius:6px;overflow:hidden;background:{TRACK}">{bar}</div>
            <div style="font-size:13px;opacity:.8;margin-top:6px">{legend}</div>
        </div></div>"""

def card(row, label="", button=False,dish_key="dish",  on_open=None, show_match=True, status=None):
    """A recipe as a card: picture, name, weighted match and the reason lines. status = (state, text) adds a coloured band on top"""
    picture = photo(row["recipe_id"]) # Thumbnail image
    match = f'<div style="font-size:14px;opacity:.65;margin-bottom:6px">{round(row["match"] * 100)}% match</div>' if show_match else ""
    lines = f'<div style="font-size:14px;line-height:1.65">{reason(row)}</div>' if show_match else ""
    band = status_band(status[0], label, status[1]) if status else ""
    body_height = "min-height:90px;" if show_match else "min-height:48px;"
    liked = str(row["recipe_id"]) in st.session_state.liked_ids

    with st.container(border=True):
        # Thumbnail image with specific styling
        st.html(f"""
            {band}
            {f'<img src="{picture}" style="width:100%;aspect-ratio:16/10;object-fit:cover;border-radius:8px">' if picture else ''}
            <div style="margin-top:8px;{body_height}">
                <div style="font-weight:600;line-height:1.3;margin-bottom:2px">{row["recipe"]}</div>
                {match}
                {lines}
            </div>""")

        # Adds a footer with two buttons, on the left the view button, on the right, the like button
        if button:
            left, right = st.columns([3, 1.2], gap="small")
            left.button(
                "View",
                key=f"see {row['recipe_id']}",
                on_click=on_open or select_dish,
                args=[row["recipe"]] if on_open else [row["recipe"], dish_key],
                width="stretch",
            )
            right.button(
                "",
                key=f"card_liked_{row['recipe_id']}" if liked else f"card_like_{row['recipe_id']}",
                on_click=toggle_like,
                args=[row["recipe_id"]],
                icon=":material/favorite:" if liked else ":material/favorite_border:",
                help="Remove from my likes" if liked else "Save to my likes",
                width="stretch",
            )

# Styling purposes
def orbit(ingredients):
    """The recipe as a picture. ingredients = [(name, importance, state, note)], most important first.
    The dish is in the middle: the closer, bigger and thicker an ingredient, the more it matters."""
    radius = lambda importance: 62 + 118 * (1 - importance)
    parts = []
    for level in ("Essential", "Supporting"):      # two dashed rings as a reference
        parts.append(f'<circle cx="230" cy="200" r="{radius(TIERS[level])}" fill="none" stroke="{TEXT}" '
                     f'stroke-opacity=".25" stroke-dasharray="3 5"/>')
    parts.append(f'<text x="230" y="{195 - radius(0.85)}" text-anchor="middle" font-size="10.5" opacity=".7">ESSENTIAL</text>')
    parts.append(f'<text x="230" y="{195 - radius(0.25)}" text-anchor="middle" font-size="10.5" opacity=".7">'
                 f'OPTIONAL</text>')
    for position, (name, importance, state, note) in enumerate(ingredients):
        angle = 2 * math.pi * position / len(ingredients) - math.pi / 2 + 0.35
        x, y = 230 + radius(importance) * math.cos(angle), 200 + radius(importance) * math.sin(angle)
        size, side = 6 + 12 * importance, 1 if math.cos(angle) >= 0 else -1
        parts.append(f"""
            <line x1="230" y1="200" x2="{x}" y2="{y}" stroke="{COLORS[state]}" stroke-width="{1 + 6 * importance}"
                  stroke-linecap="round" opacity=".55"/>
            <circle cx="{x}" cy="{y}" r="{size}" fill="{COLORS[state]}"/>
            <text x="{x + side * (size + 5)}" y="{y + 4}" text-anchor="{'start' if side == 1 else 'end'}"
                  font-size="12" font-weight="500">{name}</text>""")
    parts.append(f'<circle cx="230" cy="200" r="30" fill="{ACCENT}"/>'
                 f'<text x="230" y="204" text-anchor="middle" font-size="12" font-weight="600" fill="#fffdf8">dish</text>')
    return as_image(f'<svg viewBox="0 0 460 400" fill="{TEXT}">{"".join(parts)}</svg>')

# Styling purposes for the importance list.
def importance_list(ingredients):
    """The same ingredients as a list, grouped by importance level, with a bar for the importance"""
    html, rest = "", ingredients
    for level, minimum in TIERS.items():
        group, rest = [i for i in rest if i[1] >= minimum], [i for i in rest if i[1] < minimum]
        if group:
            html += f'<div style="font-size:11.5px;letter-spacing:.07em;opacity:.7;margin-top:12px">{level.upper()}</div>'
        for name, importance, state, note in group:
            html += f"""<div style="display:flex;align-items:center;gap:8px;font-size:14px;margin-top:4px">
                {dot(state)}<span style="width:8.5em">{name}</span>
                <span style="flex:1;height:6px;border-radius:3px;background:{TRACK}">
                    <span style="display:block;width:{importance:.0%};height:6px;border-radius:3px;background:{ACCENT}"></span></span>
                <span style="width:8em;text-align:right;opacity:.7;font-size:13px">{note}</span></div>"""
    return html

#################### BROWSER STORAGE AND PAGE CONFIGURATION ###########################
# Registered once. The sidebar mounts it; likes stay in this browser, not in the URL.
# setStateValue only runs once: calling it on every remount queued a rerun that ate the
# first starter-pantry click (the pantry filled only after a second click).
_likes_store = st.components.v2.component(
    "likes_store",
    js="""
    export default function(component) {
      const { data, setStateValue } = component;
      const key = "liked_recipes";
      if (!window.__likedRecipesRead) {
        window.__likedRecipesRead = true;
        let stored = [];
        try {
          const parsed = JSON.parse(localStorage.getItem(key) || "[]");
          if (Array.isArray(parsed)) stored = parsed.map(String);
        } catch (e) {
          stored = [];
        }
        setStateValue("stored", stored);
      }
      if (data && data.write) {
        const next = JSON.stringify(data.ids || []);
        if (localStorage.getItem(key) !== next) localStorage.setItem(key, next);
      }
    }
    """,
)


st.set_page_config(page_title="What can I cook?", page_icon="🍳", layout="wide")
st.html("""<style>
        .block-container {max-width: 1100px}
        #recipe-details {scroll-margin-top: 5rem}
        iframe[title="Scroll to the recipe"] {height: 0 !important; border: 0; display: block}
        .st-key-likes_store {height: 0 !important; min-height: 0 !important; margin: 0; padding: 0; border: 0; overflow: hidden}
        [class*="st-key-card_like"] button {padding-inline: 0}
        [class*="st-key-card_liked_"] span[data-testid="stIconMaterial"] {color: #d03b3b}
    </style>""")    # wide enough for 4 cards, not the full screen
driver = connect()

################ SIDEBAR AND PANTRY INPUT #######################
# Settings, found on the left part of the app
# Handles whether we use substitutions, missing ingredients, strictness for ingredient scores
with st.sidebar:
    st.header("Settings")
    strictness = st.radio("How strict?", list(STRICTNESS), index=1, format_func=STRICTNESS_LABELS.get,
                          help="Based on how important each ingredient is to its recipe, from 0 to 1. "
                               "A looser setting treats garnishes as optional.")
    use_subs = st.toggle("Allow substitutes", value=True, help="For example lard instead of butter")
    max_missing = st.slider("Allow up to this many missing ingredients", 0, 3, 2)
    graph_method = st.selectbox("Graph method", GRAPH_METHODS, index=GRAPH_METHODS.index(GRAPH_METHOD),
                                format_func={"ppr": "PageRank + Louvain", "node2vec": "node2vec"}.get,
                                help="How taste and the substitute choice use the recipe graph. "
                                     "node2vec trains embeddings the first time (a few seconds).")

    # Selects recipes and context required based on current strictness
    all_recipes = with_strictness(cached_recipes(), STRICTNESS[strictness])
    sub_context =cached_graph_context(graph_method)
    types = sorted({r["macro_category"] for r in all_recipes if r["macro_category"]})
    chosen_types = st.multiselect("Recipe types", types, placeholder="All types")

    recipe_ids = {r["recipe"]: r["recipe_id"] for r in all_recipes}
    name_by_id = {str(recipe_id): name for name, recipe_id in recipe_ids.items()}
    if "liked_ids" not in st.session_state:
        st.session_state.liked_ids = []
    if "likes_ready" not in st.session_state:
        st.session_state.likes_ready = False

    # stored is None until the browser answers. Writing before that would save [] over real likes.
    likes_state = _likes_store(
        data={"write": st.session_state.likes_ready, "ids": list(st.session_state.liked_ids)},
        key="likes_store", height=1, width="content", on_stored_change=lambda: None)
    if not st.session_state.likes_ready:
        stored = likes_state.get("stored")
        if isinstance(stored, list):
            st.session_state.liked_ids = unique_ids(stored)
            st.session_state.likes_ready = True

    def on_liked_change():
        # Ids missing from recipe_ids were hidden by a stricter setting. Keep them.
        st.session_state.likes_ready = True
        visible = {str(recipe_id) for recipe_id in recipe_ids.values()}
        selected = [str(recipe_ids[name]) for name in st.session_state.liked if name in recipe_ids]
        chosen = set(selected)
        kept = [i for i in st.session_state.liked_ids if i not in visible or i in chosen]
        st.session_state.liked_ids = unique_ids(kept + selected)

    # Set the widget value before it is created. Hidden likes are not options, so they stay out of it.
    if st.session_state.likes_ready:
        visible_names = [name_by_id[i] for i in st.session_state.liked_ids if i in name_by_id]
        if st.session_state.get("liked") != visible_names:
            st.session_state.liked = visible_names

    st.multiselect("Recipes you like", list(recipe_ids), key="liked", placeholder="Optional", select_all=False,
                   on_change=on_liked_change,
                   help="Recipes close to these rank higher and count more when choosing what to buy")
    hidden = sum(i not in name_by_id for i in st.session_state.liked_ids)
    if hidden == 1:
        st.caption("1 liked recipe is hidden by this setting.")
    elif hidden:
        st.caption(f"{hidden} liked recipes are hidden by this setting.")
    id_by_str = {str(recipe_id): recipe_id for recipe_id in recipe_ids.values()}
    taste = taste_scores(sub_context, [id_by_str[i] for i in st.session_state.liked_ids if i in id_by_str])

recipes = [r for r in all_recipes if not chosen_types or r["macro_category"] in chosen_types]

####################### PAGES AND NAVIGATION ########################################
# Pantry
st.title("What can I cook?")
st.caption("Salt, black pepper, oil, water and ice are assumed to be in your pantry.")

if "pantry" not in st.session_state:
    known = set(cached_ingredients())
    st.session_state.pantry = [item for item in st.query_params.get_all("p") if item in known]
pantry = st.multiselect("Your ingredients", cached_ingredients(), key="pantry", select_all=False)

with st.container(horizontal=True, gap="xsmall"):
    for name, items in STARTER_PANTRIES.items():
        st.button(name, on_click=set_pantry, args=[items])
    st.button("Clear", on_click=set_pantry, args=[[]])
sync_pantry_url(pantry)

################### PAGE HELPERS AND UI #####################

# In case there are no chosen recipes, we can chose among different options
def nothing_to_show():
    """The pages that need a pantry say what is missing instead of being blank"""
    if not pantry:
        st.info("Pick your ingredients, or start from one of the pantries above.")
        return True
    if not ranked:
        st.write("No recipes match. Try adding ingredients, allowing substitutes or a less strict setting.")
        return True
    return False

# Showing the details of a specific recipe
def show_details(row):
    """One recipe in detail: like button, importance graph, amounts, photo and instructions"""
    info, ingredients = recipe_details(driver, row["recipe_id"])

    amounts = pd.DataFrame(ingredients)
    amounts["amount"] = [f"{q:g} {u}" if pd.notna(q) else u.replace("_", " ")
                         for q, u in zip(amounts["quantity"], amounts["unit"])]
    picture = photo(row["recipe_id"])
    if picture and picture.endswith("/medium"):
        picture = picture.removesuffix("/medium")

    with st.expander("Amounts and instructions", expanded=True):
        if picture:
            shot, sheet = st.columns([1, 1.4])
            shot.image(picture, width="stretch")
            sheet.dataframe(amounts[["ingredient", "amount"]], hide_index=True)
        else:
            st.dataframe(amounts[["ingredient", "amount"]], hide_index=True)
        st.write(info["instructions"])
        if info["source_url"]:
            st.write(f"[Original recipe]({info['source_url']})")
    scroll_to_recipe()

def recipe_detail_section(rows, key="dish"):
  st.html('<div id="recipe-details"></div>')
  st.subheader("Recipe details")
  names = [r["recipe"] for r in rows]
  if st.session_state.get(key) not in names:
    st.session_state[key] = names[0]
  show_details(rows[names.index(st.selectbox("Recipe", names, key=key))])

def ranking_table():
    """Builds the full ranked DataFrame and rank-shift column"""
    if not ranked:
        return pd.DataFrame(), []
    
    # where each recipe would be if every ingredient counted the same (the ranking before the weights)
    plain_order = sorted(ranked, key=lambda r: (len(r["missing"]), -r["plain_match"], r["recipe"]))
    plain_position = {r["recipe_id"]: position for position, r in enumerate(plain_order)}

    table = pd.DataFrame(ranked)
    table["moved"] = [plain_position[recipe_id] - position for position, recipe_id in enumerate(table["recipe_id"])]
    table["missing"] = table["missing"].str.join(", ")
    table["swaps"] = table["swaps"].str.join(", ")
    columns = ["recipe", "type", "match"] + (["taste"] if taste else []) + ["missing", "swaps"]
    return table, columns

def tonight():
    if nothing_to_show():
        return
    one_away = sum(1 for row in ranked if len(row["missing"]) == 1)
    ready = f"{cookable} recipes are ready to cook" if cookable else "Nothing is fully ready yet"
    st.subheader(f"{ready}. {one_away} are one ingredient away.")
    st.caption("Pick a recipe to see which ingredients carry it and which you can leave out.")

    for start in (0, 4):
        for column, row in zip(st.columns(4), ranked[start:start + 4]):
            with column:
                card(row, button=True)

    table, columns = ranking_table()
    with st.expander(f"All {len(ranked)} recipes you can cook or almost cook"):
        st.dataframe(table[columns], hide_index=True,
                     column_config={"match": st.column_config.ProgressColumn(
                                        "match", min_value=0, max_value=1,
                                        help="Share of the recipe you have, weighted by ingredient importance"),
                                    "taste": st.column_config.ProgressColumn(
                                        "taste", min_value=0, max_value=1,
                                        help="How close it is to the recipes you like")})

    recipe_detail_section(ranked, key="dish")

# Shopping screen
def shop():
    st.caption("Find the single ingredient that unlocks the most new recipes, plus a 3-item shopping list.")
    if nothing_to_show():
        return
    col1, col2 = st.columns(2)
    col1.metric("Recipes you can cook now", cookable)
    if steps:
        col2.metric("After buying 3 more ingredients", steps[-1]["cookable_total"])

    if best:
        top = best[0]
        if top["completes"] > 0:
            st.subheader(f"Buy {top['ingredient']} and {top['completes']} new recipes open up")
            st.caption("It is the only ingredient missing from each of them.")
            for column, name in zip(st.columns(4), top["unlocked"]):
                if photo(recipe_ids[name]):
                    column.image(photo(recipe_ids[name]), width="stretch")
                column.caption(name)
        else:
            st.subheader(f"Buy {top['ingredient']}")
            st.caption(f"It does not complete a recipe on its own, but it leaves {top['nearly']} recipes "
                       f"one ingredient away.")
        st.button(f"Add {top['ingredient']} to my pantry", on_click=set_pantry, args=[pantry + [top["ingredient"]]])

        if len(best) > 1:
            st.markdown("**Other good options**")
            others = pd.DataFrame(best[1:])
            others["unlocks"] = others["unlocked"].apply(lambda u: ", ".join(u) if u else "—")
            st.dataframe(
                others[["ingredient", "completes", "nearly", "unlocks"]],
                hide_index=True,
                column_config={
                    "completes": "recipes completed",
                    "nearly": st.column_config.Column(
                        "1 step away",
                        help="Recipes left missing only one ingredient",
                    ),
                },
            )
    else:
        st.write("No ingredient brings a new recipe within reach.")

    if steps:
        st.markdown("**Shopping list (top 3)**")
        st.dataframe(pd.DataFrame(steps)[["ingredient", "completes", "cookable_total"]], hide_index=True,
                     column_config={"completes": st.column_config.NumberColumn(
                                        "added recipes", format="+%d",
                                        help="New recipes unlocked by this ingredient"),
                                    "cookable_total": st.column_config.ProgressColumn(
                                        "total you can cook", format="%d", min_value=0,
                                        help="Recipes you can cook after buying everything up to this step",
                                        max_value=steps[-1]["cookable_total"])})
        st.caption("Each step picks the single ingredient that unlocks the best new recipes given what you already have.")

# Weekly plan
def week():
    st.caption("Proposes a varied meal plan. Provides a shopping list for the week")
    if nothing_to_show():
        return
    if plan:
        to_buy = sorted({ingredient for day in plan for ingredient in day["missing"]})
        st.subheader(f"{len(plan)} dinners from your pantry, {len(to_buy)} things to buy")
        st.html(week_summary(plan))
        for column, day in zip(st.columns(len(plan)), plan):
            with column:
                card(day, label=f"Day {day['day']}", button=True, on_open=open_from_plan, status=day_status(day))
        st.write(f"**Shopping for the week:** {', '.join(to_buy) or 'nothing'}")
        st.caption("Main dishes only. Each day takes the best match that is not too similar to the days before. "
                   "What you buy for one day counts as available for the next ones.")
    else:
        st.write("No main dishes match. Try adding ingredients or showing recipes that miss more.")

# Liked recipes
def liked():
    st.caption("Your liked recipes.")
    liked_ids = st.session_state.get("liked_ids", [])
    by_id = {str(recipe["recipe_id"]): recipe for recipe in all_recipes}
    rows = [
        score_recipe(by_id[recipe_id], pantry, use_subs, sub_context, taste)
        for recipe_id in liked_ids
        if recipe_id in by_id
    ]
    missing = sum(recipe_id not in by_id for recipe_id in liked_ids)

    if not liked_ids:
        st.info("Save recipes with Save to my likes, or pick them under Recipes you like.")
        return
    if not rows:
        st.info("Your liked recipes are hidden by the current settings.")
        return

    label = f"{len(rows)} liked recipes"
    if missing:
        label += f" ({missing} hidden by this setting)"
    st.subheader(label)
    st.caption("Match against your pantry when you have one. Otherwise just the recipes you saved.")

    for start in range(0, len(rows), 4):
        for column, row in zip(st.columns(4), rows[start:start + 4]):
            with column:
                card(row, button=True, dish_key="liked_dish", show_match=bool(pantry))

    recipe_detail_section(rows, key="liked_dish")

# Kitchen, explains our algorithm and how that works
def kitchen():
    st.caption("How does our app actually work?")

    if not ranked:
        st.info("Pick your ingredients to see how your pantry leans and why the weights matter.")
        return

    # Graph with ingredient Importance
    st.subheader("Ingredient Importance")
    names = [r["recipe"] for r in ranked]
    default_dish = st.session_state.get("dish")
    if st.session_state.get("explain_dish") not in names:
        st.session_state.explain_dish = default_dish if default_dish in names else names[0]
    row = ranked[names.index(st.selectbox("Inspect a recipe", names, key="explain_dish"))]

    info, ingredients = recipe_details(driver, row["recipe_id"])
    swaps = {swap.split(" instead of ")[1].rsplit(" (", 1)[0]: swap.split(" instead of ")[0] for swap in row["swaps"]}

    shown = []
    for i in ingredients:
        name = i["ingredient"]
        if i["is_staple"]:
            continue
        elif name in pantry:
            shown.append((name, i["importance"], "have", "you have it"))
        elif name in swaps:
            shown.append((name, i["importance"], "swap", f"use {swaps[name]}"))
        elif name in row["missing"]:
            shown.append((name, i["importance"], "missing", "missing"))
        else:
            shown.append((name, i["importance"], "optional", "skip it"))

    with st.container(border=True):
        left, right = st.columns([1.1, 1])
        left.html(f'<img src="{orbit(shown)}" style="width:100%">')
        left.html('<div style="font-size:13px;opacity:.8">' + " &nbsp; ".join(dot(state) + text for state, text in [
            ("have", "you have it"), ("swap", "swap from your pantry"), ("missing", "missing"),
            ("optional", "you can skip it")]) + "</div>")
        right.markdown(f"**{info['name']}**")
        right.caption(" · ".join(filter(None, [info["area"], info["category"], f"match {row['match']:.0%}"]))
                        + ". The closer to the dish, the more the ingredient matters. The larger the circle, the larger its actual weight")
        right.html(importance_list(shown))
    # add a little space here
    st.write("")
    # Why the weights matter, using the recipe picked above
    st.subheader("Why the weights matter")
    st.markdown("Missing the chicken in a curry isn't the same as missing the parsley on top. "
                "Counting treats both as one missing ingredient. We weight each ingredient by its importance.")

    a, b = st.columns(2)
    a.metric("Counting", f"{row['plain_match']:.0%}")
    b.metric("Weighted", f"{row['match']:.0%}", delta=f"{row['match'] - row['plain_match']:+.0%}")

    gaps = [f"{name} ({imp:.2f})" for name, imp, state, _ in shown if state != "have"]
    if row["match"] >= row["plain_match"]:
        why = "Weighted is higher because what you don't have isn't very important"
    else:
        why = "Weighted is lower because you're missing important ingredients"
    st.caption(f"{why}: {', '.join(gaps) or 'nothing'}.")

    # Cuisine profile: every recipe within reach adds its match to its area
    areas = Counter()
    for r in ranked:
        if r["area"]:
            areas[r["area"]] += r["match"]
    if areas:
        st.subheader(f"Your kitchen leans {areas.most_common(1)[0][0]}")
        st.bar_chart(pd.DataFrame(areas.most_common(6), columns=["cuisine", "score"]), x="cuisine", y="score",
                     horizontal=True, sort=False)
        st.caption("Score = sum of the match of the recipes within reach, by cuisine.")

    if best:
        st.subheader("How Shop Smarter ranks ingredients")
        st.markdown("Each ingredient earns points for the recipes it would let you cook: "
                    "**about 1 point** for every recipe it completes (more if it's close to recipes you like), "
                    "and **0.1** for every recipe it brings one step closer. Similar dishes count less "
                    "(a 2nd dessert is worth ½, a 3rd ⅓), so unlocking five desserts doesn't win automatically.")

        top = pd.DataFrame(best[:3])
        top["unlocks"] = top["unlocked"].apply(lambda names: ", ".join(names[:3]) + ("…" if len(names) > 3 else ""))
        st.dataframe(top[["ingredient", "value", "completes", "nearly", "unlocks"]], hide_index=True,
                     column_config={"value": st.column_config.NumberColumn("points", format="%.2f"),
                                    "completes": "completes",
                                    "nearly": "1 step closer",
                                    "unlocks": "lets you cook"})

        # Explain the ranking with the user's own results (e.g. beef beats pork)
        first = best[0]
        most_nearly = max(best, key=lambda r: r["nearly"])
        if most_nearly is not first:
            st.caption(f"**{most_nearly['ingredient'].capitalize()}** brings more recipes one step closer "
                       f"({most_nearly['nearly']} vs {first['nearly']}), but **{first['ingredient']}** finishes "
                       f"{first['completes']} recipes right away, and a finished recipe is worth ten times a near-miss.")

        st.caption("The 3-item shopping list repeats this: buy the top ingredient, add it to your pantry, then rank again.")


   


# The pages that go in the header
COOK_PAGE = st.Page(tonight, title="Cook Now", icon=":material/skillet:", default=True)
page = st.navigation([
    COOK_PAGE,
    st.Page(shop, title="Shop Smarter", icon=":material/shopping_cart:"),
    st.Page(week, title="Meal Plan", icon=":material/calendar_month:"),
    st.Page(liked, title="Liked Recipes", icon=":material/favorite:"),
    st.Page(kitchen, title="How It Works", icon=":material/insights:"),
], position="top")

# Everything is calculated once, the pages only show it
# The pages are built on every run, also with an empty pantry. Stopping before st.navigation
# left the first pantry click without pages, so it showed no recipes.
# Avoids computing every pages results on every rerun
cookable, ranked, best, steps, plan = 0, [], [], [], []
if pantry:
    cookable = count_cookable(recipes, pantry, use_subs)
    ranked = rank_recipes(recipes, pantry, use_subs, max_missing, sub_context=sub_context, taste=taste)
    if page.title in ("Shop Smarter", "How It Works"):
        best = best_next_ingredients(recipes, pantry, use_subs, top_n=5, taste=taste, sub_context=sub_context)
        steps = shopping_list(recipes, pantry, use_subs, k=3, taste=taste, sub_context=sub_context)
    if page.title == "Meal Plan":
        plan = meal_plan(recipes, pantry, use_subs, max_missing, sub_context, taste)
page.run()
