"""Adds TheMealDB thumbnail URLs to data/recipes_canonical.parquet.

Run from the project root, before database/load_neo4j.py:

    python database/add_thumbnails.py
"""
import string
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parent.parent / 'data'
URL = 'https://www.themealdb.com/api/json/v1/1/search.php?f='


def fetch_thumbnails():
    rows, seen = [], set()
    for letter in string.ascii_letters:
        meals = requests.get(URL + letter, timeout=30).json().get('meals') or []
        for meal in meals:
            if meal['idMeal'] in seen:
                continue
            seen.add(meal['idMeal'])
            rows.append({'recipe_id': int(meal['idMeal']), 'thumbnail': meal['strMealThumb']})
    return pd.DataFrame(rows)


def main():
    recipes = pd.read_parquet(DATA / 'recipes_canonical.parquet')
    recipes = recipes.drop(columns=['thumbnail'], errors='ignore')
    recipes = recipes.merge(fetch_thumbnails(), on='recipe_id', how='left')
    missing = int(recipes['thumbnail'].isna().sum())
    recipes.to_parquet(DATA / 'recipes_canonical.parquet', index=False)
    print(f"{len(recipes) - missing} thumbnails, {missing} missing")


if __name__ == '__main__':
    main()
