
create table if not exists recipes (
    recipe_id           bigint primary key,
    name                text not null,
    category            text not null,
    area                text not null,
    instructions        text not null,
    source_url          text,              -- 11 recipes have no source
    macro_category      text not null,
    canonical_dish_name text not null
);

create table if not exists recipe_ingredients (
    recipe_id               bigint not null references recipes (recipe_id) on delete cascade,
    ingredient              text not null,
    measure                 text,         
    standardized_ingredient text not null,
    primary key (recipe_id, ingredient)
);

create index if not exists idx_recipe_ingredients_std
    on recipe_ingredients (standardized_ingredient);

create or replace view recipe_ingredient_edges as
select distinct recipe_id, standardized_ingredient
from recipe_ingredients;

alter table recipes enable row level security;
alter table recipe_ingredients enable row level security;

drop policy if exists "public read" on recipes;
create policy "public read" on recipes for select using (true);

drop policy if exists "public read" on recipe_ingredients;
create policy "public read" on recipe_ingredients for select using (true);
