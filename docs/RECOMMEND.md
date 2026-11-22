---
noteId: "76665780de2911f1b82c6bd0e9b071fe"
tags: []

---

# What can I cook, and what should I buy next?

Pick your ingredients and get the recipes you can cook, the best ingredient to buy next, a 3-item shopping list and a 5-day meal plan.

- `app.py`: Streamlit dashboard with four pages in the top bar: Tonight (recipe cards and one recipe in detail), Next shop (what to buy), This week (meal plan) and My kitchen (cuisine profile and the effect of the weights). Recipe pictures come from TheMealDB
- `database/recommend.py`: the logic
- `database/check_recommend.py`: checks the results are exact

## Setup

1. Add a `.env` file in the project root with your Aura instance credentials:
   ```
   NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=...
   ```
2. `pip install neo4j pandas pyarrow streamlit python-dotenv networkx scipy gensim scikit-learn` (gensim is only needed to train node2vec again, scikit-learn only for the benchmarks)
3. Load the graph once: `python database/load_neo4j.py --reset`

## Run

```bash
streamlit run app2.py
python database/recommend.py egg flour milk
```

## Rules

- Salt, black pepper, oil, water and ice are always assumed to be in your pantry.
- An ingredient is required if its importance is ≥ 0.4 by default. You can change this in the sidebar. A recipe is cookable when no required ingredient is missing.
- A substitute in your pantry can cover a missing ingredient, for example lard instead of butter.
- The match of a recipe is weighted by importance, and a swap counts for its substitute score.
- The best ingredient is ranked by the value of the recipes it unlocks, not by how many. The "recipes completed" count next to it is exact. The 3-item shopping list is greedy.

## How it's calculated

**Loading the data.** One Cypher query (`load_recipes`) gets every recipe with all its non-staple ingredients and their importance, each ingredient's substitutes with score ≥ 0.7 (best first), and the recipe's category, type and area. Ingredients with importance ≥ the setting are marked as required. Everything else is plain Python over that list.

**Checking a recipe** (`check_recipe`). Each ingredient goes into one of three lists:
- **have**: it's in your pantry
- **swap**: it isn't in your pantry, but one of its substitutes is (the best one is used)
- **missing**: neither, and the ingredient is required

It also returns the **match**: `sum(importance × cover) / sum(importance)`, where cover is 1 for have, the substitute's score for a swap and 0 otherwise. Missing the chicken costs more than missing the garnish.

**Taste** (`taste_scores`). If you pick recipes you like, every recipe is compared to them with node2vec vectors of the recipe–ingredient–category–area graph (see *Taste: node2vec* below). Every recipe gets a taste from 0 to 1 by its position in that ranking.

**Value of a recipe** (`recipe_value`). `min(1, ingredients / 5) × (1 + 2 × taste)`: 1 for a normal recipe, less for very small ones, up to 3 for recipes close to your likes.

Your pantry always includes the staples, so oil can stand in for butter.

### Sidebar settings
| Setting | What it does |
|---|---|
| Which ingredients must you have? | Sets the minimum importance for an ingredient to be required: every ingredient = 0, skip optional extras = 0.4, main ingredients only = 0.6 |
| Allow substitutes | When off, nothing goes into swap. Every ingredient you don't have counts as missing |
| Show recipes missing up to | `max_missing` for the recipes table (0 to 3) |
| Recipe types | Keeps only recipes whose MacroCategory is selected (Meat, Dessert, ...). This filters every result on the page |
| Recipes you like | Optional. Gives every recipe a taste score, used to rank recipes and to value what an ingredient unlocks |

### Results
| What you see | How it's calculated |
|---|---|
| **Recipes you can cook now** | Number of recipes with nothing missing |
| **After buying 3 more ingredients** | The cookable total after the last shopping list step. The `+N` is that total minus the current one |
| **Best ingredient to buy** | See below |
| **value** | What the ingredients to buy are ranked by, see below |
| **recipes completed** | How many recipes become cookable if you buy that ingredient |
| **recipes 1 step away** | Recipes missing 2 ingredients where that ingredient covers one of them, so they'd be missing only 1 |
| **Shopping list** | Greedy: take the best ingredient, add it to the pantry and repeat 3 times. "added recipes" = recipes completed at that step, "total you can cook" = running total |
| **Add to my pantry** | Adds the best ingredient to your pantry, and everything recalculates |
| **match** (recipes table) | Importance-weighted share of the recipe you have, see `check_recipe` above |
| **moved** (recipes table) | Positions gained or lost compared with the ranking where every ingredient counts the same. It shows the effect of the weights |
| **taste** (recipes table) | Only shown when you picked recipes you like |
| **Recipes table** | Recipes where you have or can swap at least one ingredient and miss at most `max_missing`. Sorted by fewest missing, then highest match × (1 + 2 × taste), then name |
| **Recipe cards** | Picture, weighted match and one line: what to buy, what to swap and how many optional ingredients you can skip |
| **Your kitchen leans ...** | For every recipe within reach, its match is added to its cuisine (area). The highest total names the kitchen |
| **Why the weights matter** | The top recipes with their match by plain counting next to the weighted match |
| **5-day meal plan** | See below |
| **Recipe graph** | The selected recipe drawn from its Neo4j ingredients (`orbit` in `app2.py`). The dish is in the middle; the closer, bigger and thicker an ingredient, the higher its importance. Colour = have / swap / missing / can skip. Next to it the same ingredients are listed by level: essential (importance ≥ 0.85), important (≥ 0.55), supporting (≥ 0.25), optional |
| **Recipe details** | Every ingredient of the recipe, staples included, with amount and importance (as a bar). Status: ✅ have, 🔁 use a substitute, ❌ missing, staple, or optional (not required and not in your pantry) |

### Best ingredient to buy (`best_next_ingredients`)
1. Skip recipes that are already cookable or miss more than 2 ingredients.
2. For each missing ingredient, list what you could buy to cover it: the ingredient itself, or one of its substitutes when substitutes are on.
3. An ingredient **completes** the recipe if it appears in all of those lists, so it covers every missing ingredient at once.
4. Each completed recipe adds its value instead of +1:
   - the recipe's value (size and taste, see above)
   - × the substitute's score when the ingredient completes it as a substitute, so sugar beats honey-for-sugar
   - ÷ k for the k-th recipe of the same category, so the 4th dessert adds less than the 1st
5. Each recipe it takes from 2 missing to 1 adds 0.1 of its value. This lets the shopping list buy towards recipes that need two ingredients.
6. Rank by value, then by completes, then alphabetically.

The "recipes completed" count is exact. `check_recommend.py` tries buying every ingredient with pandas, straight from the parquet files, and gets the same counts.

### 5-day meal plan (`meal_plan`)
1. Only main dishes are candidates (Meat, Seafood, Plant-Based, Mains / Starches), with at most `max_missing` missing ingredients.
2. Each day takes the dish with the best `match × (1 + 2 × taste) − 0.5 × similarity`, where similarity is measured against the closest dish already planned: Adamic-Adar on the recipe graph (shared ingredients, category and area, rare ones counting more), scaled so that a dish compared with itself scores 1.
3. What you buy for one day is added to the pantry, so the next days prefer dishes that reuse the same shopping.
4. The shopping for the week is everything missing across the 5 days.

On the page, each day gets a coloured band at the top of its card (`day_status`): red when something is left to buy, yellow when it relies on a swap or on something bought for an earlier day ("Uses Day 1", with a line such as "bread from Day 1"; `meal_plan` keeps these in `bought_earlier`), green when your pantry covers it. Above the days, `week_summary` counts the week's distinct ingredients as have / swap / to buy.

This is greedy (maximal marginal relevance), not the best possible week. Quantities are not tracked, so an ingredient is never used up.

### Taste: node2vec
The recipe graph links every recipe to its ingredients (weight = importance), its category (0.7) and its area (0.8). It is used for two things: the **taste** score and the variety of the meal plan (Adamic-Adar, above). Cookable recipes, the best ingredient and the shopping list are exact set logic and do not use it. Substitutes use the Gemini score only.

**How the taste score works** (`taste_scores`). Every node of the graph has a node2vec vector. The app averages the vectors of the recipes you like, takes the cosine between that average and every recipe, and scores each recipe by its position in that ranking (closest = 1), so taste is spread evenly from 0 to 1.

**How node2vec works here** (`database/embeddings.py`). Walks of 30 steps start 160 times from every node. Each step follows an edge with probability proportional to its weight, multiplied by 1/p for going back and 1/q for going forward. The graph is bipartite (recipes on one side, everything else on the other), so p and q only set back vs forward; q = 0.5 makes the walks go further. Skip-gram (gensim `Word2Vec`, 64 dimensions, window 5, 5 epochs) then gives nodes that appear near each other in the walks similar vectors. A fixed seed gives the same vectors every run. The settings are in `embeddings.SETTINGS`. We tried 10 to 160 walks per node: more walks made the vectors more stable from one training to another (77% of the taste top 10 stayed the same at 160 walks, against 42% at 10).

**Stored vectors, no training at start-up.** Training takes about a minute, so the vectors are stored in `data/node2vec_vectors.csv`: one row per node (`kind`, `name`, `d0`…`d63`), with the settings and a summary of the graph (nodes, edges, total weight) on the first line. The app reads the file in a few hundredths of a second and does not need gensim. If the recipes in Neo4j change, the summary no longer matches and the app would train on its first start; to avoid that, run `python database/recommend.py --train-node2vec` once and commit the new file.

**Why node2vec** (`benchmarks/`). `recommendation_quality.ipynb` hides the area and category of 25% of the recipes, simulates users who like 5 recipes of one area or category, and checks where each method ranks the hidden recipes of that area or category. node2vec had the best AUC for areas (0.83, against 0.77 for PageRank and 0.75 for TF-IDF) and for categories (0.79, against 0.71 and 0.74). `speed.ipynb` shows that all three answer in milliseconds (PageRank about 10 ms, the others under 1 ms), so speed does not decide between them.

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