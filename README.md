# RecipeManager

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

Most frequent ingredients.
Number of ingredients per recipe.
Recipes per category and area.

Ingredient co-ocurrence and clustering

Ranking recipes for recommendations
-the fraction of its ingredients the user has.
-List the missing ingredients and penalize recipes with many missing.
-Show partial matches (for example "you have 4 of 5") instead of only exact ones.
-Add a "buy one more ingredient" suggestion: the single ingredient that unlocks the most recipes.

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
