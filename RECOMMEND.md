---
noteId: "76665780de2911f1b82c6bd0e9b071fe"
tags: []

---

# What can I cook, and what should I buy next?

Pick your ingredients and get the recipes you can cook, the best ingredient to buy next, and a 3-item shopping list.

- `app2.py`: Streamlit dashboard
- `database/recommend.py`: the logic
- `database/check_recommend.py`: checks the results are exact

## Setup

1. Add a `.env` file in the project root with your Aura instance credentials:
   ```
   NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=...
   ```
2. `pip install neo4j pandas pyarrow streamlit python-dotenv`
3. Load the graph once: `python database/load_neo4j.py --reset`

## Run

```bash
streamlit run app2.py
python database/recommend.py egg flour milk
```

## Rules

- Salt, black pepper, oil, water and ice are always assumed to be in your pantry.
- Only ingredients with importance ≥ 0.4 count by default. You can change this in the sidebar.
- A substitute in your pantry can cover a missing ingredient, for example lard instead of butter.
- The best ingredient is exact. The 3-item shopping list is greedy.

## How it's calculated

**Loading the data.** One Cypher query (`load_recipes`) gets every recipe with its non-staple ingredients that have importance ≥ the setting, each ingredient's substitutes with score ≥ 0.7 (best first), and the recipe type. Everything else is plain Python over that list.

**Checking a recipe** (`check_recipe`). Each counted ingredient goes into one of three lists:
- **have**: it's in your pantry
- **swap**: it isn't in your pantry, but one of its substitutes is (the best one is used)
- **missing**: neither

Your pantry always includes the staples, so oil can stand in for butter.

### Sidebar settings
| Setting | What it does |
|---|---|
| Which ingredients must you have? | Sets the minimum importance: every ingredient = 0, skip optional extras = 0.4, main ingredients only = 0.6. The recipes are reloaded with that cut-off |
| Allow substitutes | When off, nothing goes into swap. Every ingredient you don't have counts as missing |
| Show recipes missing up to | `max_missing` for the recipes table (0 to 3) |
| Recipe types | Keeps only recipes whose MacroCategory is selected (Meat, Dessert, ...). This filters every result on the page |

### Results
| What you see | How it's calculated |
|---|---|
| **Recipes you can cook now** | Number of recipes with nothing missing |
| **After buying 3 more ingredients** | The cookable total after the last shopping list step. The `+N` is that total minus the current one |
| **Best ingredient to buy** | See below |
| **recipes completed** | How many recipes become cookable if you buy that ingredient |
| **recipes 1 step away** | Recipes missing 2 ingredients where that ingredient covers one of them, so they'd be missing only 1. Used to break ties |
| **Shopping list** | Greedy: take the best ingredient, add it to the pantry and repeat 3 times. "new recipes" = recipes completed at that step, "recipes you can cook" = running total |
| **Add to my pantry** | Adds the best ingredient to your pantry, and everything recalculates |
| **match** (recipes table) | (have + swaps) ÷ counted ingredients in the recipe |
| **Recipes table** | Recipes where you have or can swap at least one ingredient and miss at most `max_missing`. Sorted by fewest missing, then highest match, then name |
| **Recipe details** | Every ingredient of the recipe, staples included, with amount and importance. Status: ✅ have, 🔁 use a substitute, ❌ missing, staple, or optional (below the cut-off) |

### Best ingredient to buy (`best_next_ingredients`)
1. Skip recipes that are already cookable or miss more than 2 ingredients.
2. For each missing ingredient, list what you could buy to cover it: the ingredient itself, or one of its substitutes when substitutes are on.
3. An ingredient **completes** the recipe if it appears in all of those lists, so it covers every missing ingredient at once.
4. Add +1 for each recipe it completes, and rank by completes, then by "1 step away", then alphabetically.

This is exact. `check_recommend.py` tries buying every ingredient with pandas, straight from the parquet files, and gets the same counts.

## Looking at the data in Neo4j

Open https://console.neo4j.io, make sure the instance is running, and use **Query**:

```cypher
// What's in the database
CALL db.schema.visualization()

// One recipe with everything attached
MATCH (r:Recipe {canonical_dish_name: "shakshuka"})-[rel]-(n) RETURN r, rel, n

// A sample of the whole graph (keep the LIMIT, or the browser will choke)
MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient) RETURN r, c, i LIMIT 100

// Butter and its substitutes
MATCH (i:Ingredient {name: "butter"})-[s:CAN_SUBSTITUTE]->(sub) RETURN i, s, sub
```