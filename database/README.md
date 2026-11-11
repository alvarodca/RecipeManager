The graph database hosted in Neo4j has the following structure: 

**Nodes**

| **Label** | **Key (unique)** | **Properties** |
| -------- | -------- | -------- |
| `Recipe`| `recipe_id` | name, canonical_dish_name, instructions, source_url |
| `Ingredient`| `name` (standardized, lowercase) | `is_staple` (salt, black pepper, oil, water, ice) |
| `Category` | `name` | (Beef, Dessert, ...) |
| `MacroCategory`| `name` | (Meat, Plant-Based, ...) |
| `Area` | `name` | (British, Italian, ...) |


**Relationships**

| **Relationship** | **Properties** |
| -------- | -------- |
| `(Recipe)-[:CONTAINS]->(Ingredient)` | `quantity`, `unit`, `importance` |
| `(Recipe)-[:IN_CATEGORY]->(Category)`| none |
| `(Category)-[:PART_OF]->(MacroCategory)`| none |
| `(Recipe)-[:FROM_AREA]->(Area)` | none |
| `(Ingredient)-[:CAN_SUBSTITUTE]->(Ingredient)`| `score` |

Notes:
- There is only one recipe per `canonical_dish_name`, the one with the most ingredients (788 -> 747 recipes, 6 shakshukas -> 1).
- Recipes with area "Unknown" (183) have no `FROM_AREA` relationship, otherwise "Unknown" would be the biggest hub of the graph.
- When two lines of a recipe have the same standardized ingredient (caster sugar and demerara sugar -> sugar) they are merged into one `CONTAINS`, 6732 lines -> 6616 relationships.
- `unit` is one of `g`, `kg`, `ml`, `l`, `tsp`, `tbsp`, `cup`, `piece` or `to_taste`. `quantity` is empty when the unit is `to_taste`. Quantities are for the whole recipe, the API does not give servings.
- `importance` goes from 0 (could be left out) to 1 (essential, the dish is not the same without it).
- `CAN_SUBSTITUTE` goes in one direction (honey -> sugar does not mean sugar -> honey). `score` goes from 0.3 to 1, lower suggestions are dropped.
- Synonyms are not stored, as both recipes (`canonical_dish_name`) and ingredients (`standardized_ingredient`) are standardized.

Quantity, unit, importance and substitutes are obtained with Gemini in `data/data_enrichment.ipynb` and saved in `data/recipe_ingredients_enriched.parquet` and `data/ingredient_substitutes.parquet`.

## Building the database

1. Add the Neo4j credentials to the `.env` file in the root folder:
```
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=...
```
2. Install the driver: `pip install neo4j pandas pyarrow python-dotenv`
3. From the root folder run `python database/load_neo4j.py --reset`. `--reset` deletes everything before loading, without it the script only adds what is missing.
4. The script prints the number of nodes and relationships of each type next to the expected value.

The AuraDB Free instance is paused after 3 days without use, it has to be resumed from https://console.neo4j.io before running the app or the script.

## Checking the database

Some queries to run in the Aura console (Query tab):

```
// Ingredients of a recipe with amounts
MATCH (r:Recipe {canonical_dish_name: "shakshuka"})-[c:CONTAINS]->(i:Ingredient)
RETURN r.name, i.name, c.quantity, c.unit, c.importance ORDER BY c.importance DESC

// Most common essential ingredients
MATCH (:Recipe)-[c:CONTAINS {importance: 1.0}]->(i:Ingredient {is_staple: false})
RETURN i.name, count(*) AS recipes ORDER BY recipes DESC LIMIT 10

// What can replace butter
MATCH (:Ingredient {name: "butter"})-[s:CAN_SUBSTITUTE]->(sub:Ingredient)
RETURN sub.name, s.score ORDER BY s.score DESC

// Recipes missing only one important ingredient for the pantry egg, flour, milk
WITH ["egg", "flour", "milk"] AS pantry
MATCH (r:Recipe)-[c:CONTAINS]->(i:Ingredient {is_staple: false})
WITH r, pantry, collect(CASE WHEN c.importance >= 0.7 AND NOT i.name IN pantry THEN i.name END) AS missing,
     sum(CASE WHEN i.name IN pantry THEN 1 ELSE 0 END) AS have
WHERE size(missing) = 1 AND have > 0
RETURN r.name, missing, have ORDER BY have DESC LIMIT 20
```
