const fs = require('fs');
const path = require('path');

const DATA_DIR = path.join(__dirname, '..', 'data');
const DATA_FILE = path.join(DATA_DIR, 'recipes.json');

function ensureStore() {
  if (!fs.existsSync(DATA_DIR)) fs.mkdirSync(DATA_DIR, { recursive: true });
  if (!fs.existsSync(DATA_FILE)) fs.writeFileSync(DATA_FILE, '[]', 'utf8');
}

function readAll() {
  ensureStore();
  const raw = fs.readFileSync(DATA_FILE, 'utf8');
  try {
    return JSON.parse(raw);
  } catch {
    return [];
  }
}

function writeAll(recipes) {
  ensureStore();
  fs.writeFileSync(DATA_FILE, JSON.stringify(recipes, null, 2), 'utf8');
}

function list() {
  return readAll().sort((a, b) => (b.updatedAt || '').localeCompare(a.updatedAt || ''));
}

function get(id) {
  return readAll().find((r) => r.id === id) || null;
}

function create(recipe) {
  const recipes = readAll();
  const now = new Date().toISOString();
  const withMeta = {
    id: recipe.id || require('crypto').randomUUID(),
    createdAt: now,
    updatedAt: now,
    favorite: false,
    ...recipe,
  };
  recipes.push(withMeta);
  writeAll(recipes);
  return withMeta;
}

function update(id, patch) {
  const recipes = readAll();
  const idx = recipes.findIndex((r) => r.id === id);
  if (idx === -1) return null;
  recipes[idx] = {
    ...recipes[idx],
    ...patch,
    id: recipes[idx].id,
    createdAt: recipes[idx].createdAt,
    updatedAt: new Date().toISOString(),
  };
  writeAll(recipes);
  return recipes[idx];
}

function remove(id) {
  const recipes = readAll();
  const next = recipes.filter((r) => r.id !== id);
  const removed = next.length !== recipes.length;
  writeAll(next);
  return removed;
}

function allTags() {
  const tags = new Set();
  for (const r of readAll()) {
    for (const t of r.tags || []) tags.add(t);
  }
  return [...tags].sort((a, b) => a.localeCompare(b));
}

module.exports = { list, get, create, update, remove, allTags };
