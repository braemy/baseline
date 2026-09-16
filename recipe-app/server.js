const express = require('express');
const path = require('path');
const db = require('./lib/db');
const { parseRecipeUrl } = require('./lib/parseRecipeUrl');
const { parsePastedText } = require('./lib/parsePastedText');

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json({ limit: '2mb' }));
app.use(express.static(path.join(__dirname, 'public')));

function sanitizeRecipeInput(body) {
  return {
    title: (body.title || 'Untitled recipe').trim(),
    description: body.description || null,
    image: body.image || null,
    author: body.author || null,
    servings: body.servings || null,
    prepTime: body.prepTime || null,
    cookTime: body.cookTime || null,
    totalTime: body.totalTime || null,
    ingredients: Array.isArray(body.ingredients) ? body.ingredients : [],
    instructions: Array.isArray(body.instructions) ? body.instructions : [],
    tags: Array.isArray(body.tags) ? body.tags : [],
    nutrition: body.nutrition || null,
    sourceUrl: body.sourceUrl || null,
    sourceType: body.sourceType || 'manual',
    notes: body.notes || null,
    favorite: Boolean(body.favorite),
  };
}

app.get('/api/recipes', (req, res) => {
  const { q, tag } = req.query;
  let recipes = db.list();

  if (q) {
    const needle = String(q).toLowerCase();
    recipes = recipes.filter((r) => {
      const haystack = [
        r.title,
        r.description,
        ...(r.tags || []),
        ...(r.ingredients || []).map((i) => (typeof i === 'string' ? i : i.raw)),
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase();
      return haystack.includes(needle);
    });
  }

  if (tag) {
    recipes = recipes.filter((r) => (r.tags || []).includes(tag));
  }

  res.json(recipes);
});

app.get('/api/tags', (req, res) => {
  res.json(db.allTags());
});

app.get('/api/recipes/:id', (req, res) => {
  const recipe = db.get(req.params.id);
  if (!recipe) return res.status(404).json({ error: 'Recipe not found' });
  res.json(recipe);
});

app.post('/api/recipes', (req, res) => {
  const recipe = db.create(sanitizeRecipeInput(req.body));
  res.status(201).json(recipe);
});

app.put('/api/recipes/:id', (req, res) => {
  const updated = db.update(req.params.id, sanitizeRecipeInput(req.body));
  if (!updated) return res.status(404).json({ error: 'Recipe not found' });
  res.json(updated);
});

app.patch('/api/recipes/:id', (req, res) => {
  const updated = db.update(req.params.id, req.body);
  if (!updated) return res.status(404).json({ error: 'Recipe not found' });
  res.json(updated);
});

app.delete('/api/recipes/:id', (req, res) => {
  const removed = db.remove(req.params.id);
  if (!removed) return res.status(404).json({ error: 'Recipe not found' });
  res.status(204).end();
});

app.post('/api/import/url', async (req, res) => {
  const { url } = req.body || {};
  if (!url || typeof url !== 'string') {
    return res.status(400).json({ error: 'A url is required' });
  }
  let parsed;
  try {
    parsed = new URL(url);
  } catch {
    return res.status(400).json({ error: 'That does not look like a valid URL' });
  }
  if (!['http:', 'https:'].includes(parsed.protocol)) {
    return res.status(400).json({ error: 'Only http/https URLs are supported' });
  }

  try {
    const draft = await parseRecipeUrl(url);
    res.json(draft);
  } catch (err) {
    res.status(502).json({ error: `Could not import that page: ${err.message}` });
  }
});

app.post('/api/import/text', (req, res) => {
  const { text } = req.body || {};
  if (!text || typeof text !== 'string' || !text.trim()) {
    return res.status(400).json({ error: 'Paste some recipe text first' });
  }
  const draft = parsePastedText(text);
  res.json(draft);
});

app.listen(PORT, () => {
  console.log(`Recipe tracker running at http://localhost:${PORT}`);
});
