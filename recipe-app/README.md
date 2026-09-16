# Recipe Tracker

A small personal web app for collecting recipes in one normalized place, no
matter where they came from.

## What it does

- **Import from a link** — paste a recipe page URL and the app reads the
  page's [schema.org `Recipe`](https://schema.org/Recipe) structured data
  (the format almost every cooking site embeds for Google/SEO), pulling out
  title, servings, prep/cook/total time, ingredients, steps, tags, and image
  automatically. If a site doesn't publish that data, you get a blank
  editable draft instead of a failure.
- **Import from pasted text** — copy recipe text from anywhere (a past chat
  conversation, an email, a note) and paste it in. The app splits it into
  ingredients and steps using simple heuristics (looking for "Ingredients" /
  "Instructions" headers, numbered steps, quantity-led lines, etc.), then
  lets you review and fix anything before saving.
- **Manual entry** — start from a blank recipe.
- Every recipe, regardless of source, ends up in the same normalized shape:
  title, servings, times, structured ingredients (quantity/unit/name),
  ordered steps, tags, notes, and source link — so browsing, searching, and
  filtering all work the same way.
- Search across title/ingredients/tags, filter by tag, mark favorites,
  edit or delete any recipe.

### A note on "recipes from my historical discussion"

This app has no way to reach into other, separate Claude conversations —
each conversation is its own isolated session with no shared access to
past chat history. The practical way to get a recipe you discussed
previously into the tracker is the **paste text** import: open that old
conversation, copy the recipe text, and paste it in here. It's the same
end result (a normalized, searchable recipe), it just needs that one
copy/paste step.

## Running it

```bash
cd recipe-app
npm install
npm start
```

Then open http://localhost:3000 (set `PORT` to use a different port).

Recipes are stored in `data/recipes.json` (created automatically on first
run) — no database setup required.

## Notes on URL import

Some sites block automated requests or don't publish structured recipe
data; in that case the import returns an editable draft with just the
title/image so you can fill in the rest by hand. Fetching arbitrary
external URLs also requires outbound network access from wherever you run
the server — if you're running this inside a sandboxed environment with
restricted egress, URL import may not reach external sites even though the
feature itself works (verified locally in this repo against a page serving
schema.org Recipe data).

## Project layout

```
recipe-app/
  server.js              Express app + REST API
  lib/
    db.js                JSON-file storage
    parseRecipeUrl.js     schema.org/Recipe JSON-LD extraction from a URL
    parsePastedText.js    Heuristic parser for freeform pasted recipe text
    parseIngredientLine.js Splits "2 cups flour" into quantity/unit/name
  public/
    index.html, style.css, app.js   Vanilla-JS single-page frontend
```
