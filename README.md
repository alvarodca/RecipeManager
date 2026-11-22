# RecipeManager

## How to run

```
streamlit run app.py
```

It automatically opens it in the browser, if not, open http://localhost:8501


## Question/Objective

I have x ingredients what can i make with them?.

Our current project contains several features which provide the user with information about what they want to make and how they will do it.

- What can I cook now?: Recipes ranked by how much of them you have
- What should I buy next?: The one ingredient which unlocks the most recipes
- What's on my list?: The best three items to buy
- What do I eat this week?: A meal plan consisting on 5 different main dishes.

Finally, our app displays a view of how the app works on the background and how the suggestions are made.


## Data

Data is obtained from the [MealDB API](https://www.themealdb.com/api.php).

`data_extraction.ipynb`: Obtains the data from the API, sends it to csv files found in datasets

`data_cleaning.ipnyb`: Performs a small EDA and standardization of recipes and ingredients as well as removing certain ingredients or recipes.

`data_enrichment.ipnyb`: Enriches our current data providing a substitution score and importance for each ingredient in the recipe

`manual_checking.ipynb`: Obtains a small subset for all of the different notebooks. To ensure that the LLM API calls are providing reasonable results

`node2vec_vectors.csv`: Contains the embeddings from the node2vec algorithm.

Datasets -> Contain the initial and preprocessed datasets
Enrichment Batches -> Contains CSVs with the enriched data
Manual Checks -> Subsamples of our data with our marks and additional comments

## Benchmarks

Performs comparisons of different methods to see the potential advantage graph methods could have on our project.

`recommendation_quality.ipynb`: Compares TF-IDF, PageRank and node2vec for the taste score (finding recipes close to the ones you like)

`speed.ipynb`: How long each of the three methods takes, once at start-up and for every recommendation

`methods.py`: The three methods, shared by both notebooks

## Database

We use Neo4j to store our data.

`load_neo4j.py` -> Uses our parquet files to conver to a property graph

`recommend.py` -> Contains the actual functions. loading the recipes, ranking them, substitutions...

`embeddings.py` -> Applies node2vec algorithm to our current graph. Saves it in a CSV file so the algorithm is not re-run every time.

`README.md` -> Neo4j Graph Information in detail

## Dashboard

Build with streamlit

`app.py` Uses functions from `recommend.py`, provides styling values, the code which makes the dashboard possible

## State-of-the-art comparison

Pantry apps: SuperCook, Yummly, Whisk.
Recipe1M / Recipe1M+ (Salvador et al.).
"Flavor network and the principles of food pairing" (Ahn et al., 2011).
A food computing survey (for example Min et al.).
TheMealDB's own premium multi-ingredient filter.
LLMs (Claude, Gemini, ChatGPT...)

