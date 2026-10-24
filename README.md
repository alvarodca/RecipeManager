---
noteId: "b87bff70cfcf11f1a6f05d1d814db941"
tags: []

---

# RecipeManager

## How to run

```
streamlit run app.py
```

Then open http://localhost:8501

Figma: https://www.figma.com/board/kjflXm2fqTwZvQAnga2pIf/RecipeManager-%E2%80%94-Next-Steps?node-id=0-1&p=f&t=xdaA49TeRLiyJd2q-0

Following text is just a brief step by step of how the project should be made, more as a guideline. Changes can be made at any time.

## Question/Objective

I have x ingredients what can i make with them?
## Data Extraction

Tools such as TheMealDB API, Recipe API...

Most of the time will be used on normalization, name stripping and having a clean database

-Lowercase ingredients, trim spaces, and drop empty fields.
-Merge near-duplicates (for example "chicken breast" and "chicken breasts").
-Treat basics like salt, water, and oil as assumed available

Ouput of one row per (recipe, ingredient)

## Exploratory Analysis

- [x] Most frequent ingredients.
- [x] Number of ingredients per recipe.
- [ ] Recipes per category and area.

- [x] Ingredient co-ocurrence and clustering

- [ ] Ranking recipes for recommendations
  - [ ] the fraction of its ingredients the user has.
  - [ ] List the missing ingredients and penalize recipes with many missing.
        - [ ] function that takes a pantry and loops over all recipe_nodes -> Have/Missing/ Score
  - [ ] Show partial matches (for example "you have 4 of 5") instead of only exact ones.
  - [ ] Add a "buy one more ingredient" suggestion: the single ingredient that unlocks the most recipes.

### Progress (data/data_loading.ipynb)

Done:
- Bipartite graph recipes ↔ ingredients, with salt, black pepper, oil, water and ice removed
- Density and connected components
- Ingredients per recipe (degree histogram) and most frequent ingredients (degree)
- Ingredient degree on log–log scale: CCDF gives γ ≈ 2, close to scale-free
- Removed 16 recipes with 2 or fewer ingredients and the ingredients left isolated
- Co-occurrence graph with PMI weights and weak edges filtered
- Centrality (degree, betweenness, PageRank)
- Louvain communities + modularity, checked against recipe area
- K-core "core pantry" and small-world check
- Network plot coloured by community

Not done yet:
- Recipes per category and area
- Ranking recipes for recommendations (match fraction, missing ingredients, "you have 4 of 5")
- "Buy one more ingredient" suggestion
- Compare co-occurrence graph with vs without hub ingredients

## Dashboard

Input: an ingredient multi-select.
Output: a ranked recipe list showing what is missing.
A "next ingredient to add" suggestion.
A plot of the ingredient clusters or network, highlighting the user's ingredients.

## State-of-the-art comparison

Pantry apps: SuperCook, Yummly, Whisk.
Recipe1M / Recipe1M+ (Salvador et al.).
"Flavor network and the principles of food pairing" (Ahn et al., 2011).
A food computing survey (for example Min et al.).
TheMealDB's own premium multi-ingredient filter.

## Optional elements
Including a website with rankings from recipes
