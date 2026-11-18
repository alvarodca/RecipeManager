"""
Python file which performs ETL. It reads the cleaned Parquet datasets and it builds the Neo4j
graph used in our application
"""


import argparse
import os
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

DATA = Path(__file__).resolve().parent.parent / 'data'
STAPLES = {'salt', 'black pepper', 'oil', 'water', 'ice'}
BATCH_SIZE = 500

CONSTRAINTS = [('Recipe', 'recipe_id'), ('Ingredient', 'name'), ('Category', 'name'),
               ('MacroCategory', 'name'), ('Area', 'name')]

# Following section describes different nodes in our dataset. This is used as we have a property graph.
# Not only we have properties, but relationships are not that important.
# All the queries here share UNWIND, which is saying to loop through the batch of rows sent in one go
# Merge here means find this element if it already exists, if not create it. (Avoids duplicates)
# Match looks for something which already exists.
# If it is between parenthesis (...) it declared a node

# Creates/finds a MacroCategory node and a Category node. Connects them with [:PART_OF]->
CATEGORY_QUERY = '''
UNWIND $rows AS row
MERGE (m:MacroCategory {name: row.macro_category})
MERGE (c:Category {name: row.category})
MERGE (c)-[:PART_OF]->(m)
'''

# Creates an Ingredient node, provides the is_staple property
INGREDIENT_QUERY = '''
UNWIND $rows AS row
MERGE (i:Ingredient {name: row.name})
SET i.is_staple = row.is_staple
'''

# Creates Recipe Node, saves title, instructions, URL, image.... 
# Connection to the category node previously created
RECIPE_QUERY = '''
UNWIND $rows AS row
MERGE (r:Recipe {recipe_id: row.recipe_id})
SET r.name = row.name, r.canonical_dish_name = row.canonical_dish_name,
    r.instructions = row.instructions, r.source_url = row.source_url,
    r.thumbnail = row.thumbnail
WITH r, row
MATCH (c:Category {name: row.category})
MERGE (r)-[:IN_CATEGORY]->(c)
'''

# Includes the Area node, which is another property of the recipe
AREA_QUERY = '''
UNWIND $rows AS row
MATCH (r:Recipe {recipe_id: row.recipe_id})
MERGE (a:Area {name: row.area})
MERGE (r)-[:FROM_AREA]->(a)
'''

# No new node, relationship between ingredients and recipes.
# Quantity, unit and importance are stored on the arrow rather than on a specific node
CONTAINS_QUERY = '''
UNWIND $rows AS row
MATCH (r:Recipe {recipe_id: row.recipe_id})
MATCH (i:Ingredient {name: row.ingredient})
MERGE (r)-[c:CONTAINS]->(i)
SET c.quantity = row.quantity, c.unit = row.unit, c.importance = row.importance
'''

# Obtains two existing ingredient nodes, performs a can substitute relationship.
SUBSTITUTE_QUERY = '''
UNWIND $rows AS row
MATCH (i:Ingredient {name: row.ingredient})
MATCH (s:Ingredient {name: row.substitute})
MERGE (i)-[c:CAN_SUBSTITUTE]->(s)
SET c.score = row.score
'''


# Iterating through the actual data
def run_batches(session, query, df):
    # Safety check in case there were Na values (there shouldnt)
    rows = df.astype(object).where(df.notna(), None).to_dict('records')
    for start in range(0, len(rows), BATCH_SIZE):
        session.run(query, rows=rows[start:start + BATCH_SIZE]).consume()
    print(f"  {len(rows)} rows")

def main(reset):
    recipes = pd.read_parquet(DATA / 'datasets/recipes_canonical.parquet')
    enriched = pd.read_parquet(DATA / 'datasets/recipe_ingredients_enriched.parquet')
    substitutes = pd.read_parquet(DATA / 'datasets/ingredient_substitutes.parquet')

    # enriched only has one recipe per canonical dish, the one with the most ingredients
    recipes = recipes[recipes['recipe_id'].isin(enriched['recipe_id'])]

    # many cases may be for example ("beef", "meat"), we will avoid repeating writes
    categories = recipes[['category', 'macro_category']].drop_duplicates()

    # Filtering staples
    ingredient_names = pd.DataFrame({'name': sorted(enriched['ingredient'].unique())})
    ingredient_names['is_staple'] = ingredient_names['name'].isin(STAPLES)
    with_area = recipes[recipes['area'] != 'Unknown'][['recipe_id', 'area']] # Removing the unknown area value. As this distorts graph method

    # Neo4j connections
    driver = GraphDatabase.driver(os.environ['NEO4J_URI'],
                                  auth=(os.environ['NEO4J_USERNAME'], os.environ['NEO4J_PASSWORD']))
    driver.verify_connectivity()

    with driver.session() as session:
        if reset:
            print("Deleting everything")
            session.run('MATCH (n) DETACH DELETE n').consume()

        for label, key in CONSTRAINTS:
            session.run(f'CREATE CONSTRAINT {label.lower()}_{key} IF NOT EXISTS '
                        f'FOR (n:{label}) REQUIRE n.{key} IS UNIQUE').consume()

        # order matters, relationships need both nodes to exist
        steps = [
            ("Categories", CATEGORY_QUERY, categories),
            ("Ingredients", INGREDIENT_QUERY, ingredient_names),
            ("Recipes", RECIPE_QUERY, recipes),
            ("Areas", AREA_QUERY, with_area),
            ("CONTAINS", CONTAINS_QUERY, enriched),
            ("CAN_SUBSTITUTE", SUBSTITUTE_QUERY, substitutes),
        ]
        for name, query, df in steps:
            print(name)
            run_batches(session, query, df)

        expected = {
            '(:Recipe)': len(recipes),
            '(:Ingredient)': len(ingredient_names),
            '(:Category)': categories['category'].nunique(),
            '(:MacroCategory)': categories['macro_category'].nunique(),
            '(:Area)': with_area['area'].nunique(),
            '()-[:CONTAINS]->()': len(enriched),
            '()-[:IN_CATEGORY]->()': len(recipes),
            '()-[:PART_OF]->()': len(categories),
            '()-[:FROM_AREA]->()': len(with_area),
            '()-[:CAN_SUBSTITUTE]->()': len(substitutes),
        }
        print("\nFound / expected")
        for pattern, n in expected.items():
            found = session.run(f'MATCH {pattern} RETURN count(*) AS n').single()['n']
            print(f"  {pattern:<26} {found:>6} / {n:<6} {'' if found == n else '<- different'}")

    driver.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Loads the recipes graph into Neo4j from the parquet files in data/")
    parser.add_argument('--reset', action='store_true', help="delete all nodes and relationships before loading")
    main(parser.parse_args().reset)
