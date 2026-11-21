# RecipeManager

## How to run

```
streamlit run app.py
```

Then open http://localhost:8501


## Question/Objective

I have x ingredients what can i make with them?

## Data

Data is obtained from the [MealDB API](https://www.themealdb.com/api.php).

`data_extraction.ipynb`: Obtains the data from the API, sends it to csv files found in datasets

`data_cleaning.ipnyb`: Performs a small EDA and standardization of recipes and ingredients as well as removing certain ingredients or recipes.

`data_enrichment.ipnyb`: Enriches our current data providing a substitution score and importance for each ingredient in the recipe

`manual_checking.ipynb`: Obtains a small subset for all of the different notebooks. To ensure that the LLM API calls are providing reasonable results

Datasets -> Contain the initial and preprocessed datasets
Enrichment Batches -> Contains CSVs with the enriched data
Manual Checks -> Subsamples of our data with our marks and additional comments

## Benchmarks

`recommendation_quality.ipynb`: Compares TF-IDF, PageRank and node2vec for the taste score (finding recipes close to the ones you like)

`speed.ipynb`: How long each of the three methods takes, once at start-up and for every recommendation

`methods.py`: The three methods, shared by both notebooks

## Database

We use Neo4j to store our data.

`load_neo4j.py` -> Uses our parquet files to conver to a property graph

`neo4j_tutorial.ipnyb` -> Just a tutorial for reference on working with our dataset on Neo4j (could delete it)

`recommend.py` -> Contains the actual functions. loading the recipes, ranking them, substitutions...

`check_recommend.py` -> Ensures our recommend function was implemented correctly (could delete it)

`README.md` -> Graph Information

Outside the database folder the `RECOMMEND.md` file contains additional information for this.

## Dashboard

Build with streamlit


`app.py` Uses functions from `recommend.py`, provides styling values, the code which makes the dashboard possible

`streamlit_examples.ipynb`: Contains an explanation of how the streamlit and app works alltogether.

Docs contains a word document with what is implemented and what we have.

## State-of-the-art comparison

Pantry apps: SuperCook, Yummly, Whisk.
Recipe1M / Recipe1M+ (Salvador et al.).
"Flavor network and the principles of food pairing" (Ahn et al., 2011).
A food computing survey (for example Min et al.).
TheMealDB's own premium multi-ingredient filter.

