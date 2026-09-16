const cheerio = require('cheerio');
const { parseIngredientLine } = require('./parseIngredientLine');

function isoDurationToHuman(iso) {
  if (!iso || typeof iso !== 'string') return null;
  const m = iso.match(/^P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?$/i);
  if (!m) return iso;
  const [, days, hours, mins] = m;
  const parts = [];
  if (days) parts.push(`${days}d`);
  if (hours) parts.push(`${hours}h`);
  if (mins) parts.push(`${mins}m`);
  return parts.length ? parts.join(' ') : null;
}

function flatten(value) {
  if (Array.isArray(value)) return value.flatMap(flatten);
  return [value];
}

function stripHtml(str) {
  return String(str || '').replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();
}

function flattenInstructions(instructions) {
  if (!instructions) return [];
  const items = flatten(instructions);
  const steps = [];
  for (const item of items) {
    if (item == null) continue;
    if (typeof item === 'string') {
      const text = stripHtml(item);
      if (text) steps.push(text);
    } else if (typeof item === 'object') {
      const type = String(item['@type'] || '').toLowerCase();
      if (type === 'howtosection') {
        steps.push(...flattenInstructions(item.itemListElement || item.itemList));
      } else if (item.text) {
        const text = stripHtml(item.text);
        if (text) steps.push(text);
      } else if (item.name) {
        steps.push(stripHtml(item.name));
      }
    }
  }
  return steps;
}

function firstString(value) {
  if (!value) return null;
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return firstString(value[0]);
  if (typeof value === 'object') return value.name || value.url || value['@id'] || null;
  return null;
}

function extractImage(image) {
  if (!image) return null;
  if (typeof image === 'string') return image;
  if (Array.isArray(image)) return extractImage(image[0]);
  if (typeof image === 'object') return image.url || null;
  return null;
}

function findRecipeNodes(json) {
  const found = [];
  function visit(node) {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
      node.forEach(visit);
      return;
    }
    const type = node['@type'];
    const types = Array.isArray(type) ? type : [type];
    if (types.some((t) => typeof t === 'string' && t.toLowerCase() === 'recipe')) {
      found.push(node);
    }
    if (node['@graph']) visit(node['@graph']);
  }
  visit(json);
  return found;
}

function normalizeFromJsonLd(node, sourceUrl) {
  const ingredients = flatten(node.recipeIngredient || node.ingredients || [])
    .filter((x) => typeof x === 'string')
    .map(parseIngredientLine)
    .filter(Boolean);

  const instructions = flattenInstructions(node.recipeInstructions);

  const rawYield = node.recipeYield;
  const servings = Array.isArray(rawYield) ? rawYield.join(', ') : (rawYield ? String(rawYield) : null);

  const keywordTags = typeof node.keywords === 'string'
    ? node.keywords.split(',').map((s) => s.trim()).filter(Boolean)
    : Array.isArray(node.keywords) ? node.keywords : [];
  const categoryTags = flatten(node.recipeCategory || []).filter((x) => typeof x === 'string');
  const cuisineTags = flatten(node.recipeCuisine || []).filter((x) => typeof x === 'string');
  const tags = [...new Set([...keywordTags, ...categoryTags, ...cuisineTags].map((t) => t.trim()).filter(Boolean))];

  const nutrition = node.nutrition && typeof node.nutrition === 'object'
    ? {
        calories: node.nutrition.calories || null,
        protein: node.nutrition.proteinContent || null,
        fat: node.nutrition.fatContent || null,
        carbohydrates: node.nutrition.carbohydrateContent || null,
      }
    : null;

  return {
    title: firstString(node.name) || null,
    description: node.description ? stripHtml(node.description) : null,
    image: extractImage(node.image),
    author: firstString(node.author),
    servings,
    prepTime: isoDurationToHuman(node.prepTime),
    cookTime: isoDurationToHuman(node.cookTime),
    totalTime: isoDurationToHuman(node.totalTime),
    ingredients,
    instructions,
    tags,
    nutrition,
    sourceUrl,
    sourceType: 'url',
    needsManualReview: ingredients.length === 0 || instructions.length === 0,
  };
}

function fallbackFromHtml($, sourceUrl) {
  const title = $('meta[property="og:title"]').attr('content') || $('title').first().text().trim() || null;
  const description = $('meta[property="og:description"]').attr('content')
    || $('meta[name="description"]').attr('content') || null;
  const image = $('meta[property="og:image"]').attr('content') || null;

  return {
    title,
    description: description ? stripHtml(description) : null,
    image,
    author: null,
    servings: null,
    prepTime: null,
    cookTime: null,
    totalTime: null,
    ingredients: [],
    instructions: [],
    tags: [],
    nutrition: null,
    sourceUrl,
    sourceType: 'url',
    needsManualReview: true,
    note: 'No structured recipe data (schema.org/Recipe) was found on this page. Fill in ingredients and steps manually.',
  };
}

async function parseRecipeUrl(url) {
  const res = await fetch(url, {
    headers: {
      'User-Agent': 'Mozilla/5.0 (compatible; RecipeTracker/1.0; personal use)',
      Accept: 'text/html,application/xhtml+xml',
    },
    redirect: 'follow',
  });
  if (!res.ok) {
    throw new Error(`Failed to fetch page (HTTP ${res.status})`);
  }
  const html = await res.text();
  const $ = cheerio.load(html);

  const recipeNodes = [];
  $('script[type="application/ld+json"]').each((_, el) => {
    const content = $(el).contents().text();
    try {
      const json = JSON.parse(content);
      recipeNodes.push(...findRecipeNodes(json));
    } catch {
      // ignore malformed JSON-LD blocks
    }
  });

  if (recipeNodes.length > 0) {
    return normalizeFromJsonLd(recipeNodes[0], url);
  }

  return fallbackFromHtml($, url);
}

module.exports = { parseRecipeUrl };
