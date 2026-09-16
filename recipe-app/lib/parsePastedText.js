const { parseIngredientLine } = require('./parseIngredientLine');

const INGREDIENTS_HEADER = /^#*\s*ingredients\b/i;
const INSTRUCTIONS_HEADER = /^#*\s*(instructions|directions|method|steps|preparation)\b/i;
const OTHER_HEADER = /^#*\s*(notes?|tips?|nutrition|servings?|yield|prep\s*time|cook\s*time|total\s*time)\b/i;

const QTY_START_RE = /^\s*[-*••]?\s*(\d+\s+\d+\/\d+|\d+\/\d+|\d+(?:\.\d+)?)/;

function stripListMarker(line) {
  return line.replace(/^\s*(?:[-*••]|\d+[.)])\s*/, '').trim();
}

function splitInstructionBlock(lines) {
  const text = lines.join('\n').trim();
  if (!text) return [];
  // If steps are numbered ("1. ...", "2) ..."), split on those markers.
  const numbered = text.split(/\n?\s*\d+[.)]\s+/).map((s) => s.trim()).filter(Boolean);
  if (numbered.length > 1) return numbered;
  // Otherwise treat each non-empty line as a step.
  return lines.map((l) => stripListMarker(l)).filter(Boolean);
}

function parsePastedText(rawText) {
  const text = String(rawText || '').replace(/\r\n/g, '\n');
  const lines = text.split('\n');

  let title = null;
  let ingredientsStart = -1;
  let instructionsStart = -1;
  let otherStart = -1;

  lines.forEach((line, i) => {
    const trimmed = line.trim();
    if (ingredientsStart === -1 && INGREDIENTS_HEADER.test(trimmed)) ingredientsStart = i;
    else if (instructionsStart === -1 && INSTRUCTIONS_HEADER.test(trimmed)) instructionsStart = i;
    else if (otherStart === -1 && OTHER_HEADER.test(trimmed) && (ingredientsStart !== -1 || instructionsStart !== -1)) {
      otherStart = i;
    }
  });

  // Title: first non-empty line before any recognized section header.
  const firstSectionIdx = [ingredientsStart, instructionsStart].filter((n) => n !== -1).sort((a, b) => a - b)[0];
  const titleSearchEnd = firstSectionIdx !== undefined ? firstSectionIdx : lines.length;
  for (let i = 0; i < titleSearchEnd; i++) {
    const trimmed = lines[i].trim().replace(/^#+\s*/, '');
    if (trimmed) {
      title = trimmed.replace(/^recipe:?\s*/i, '');
      break;
    }
  }

  let ingredients = [];
  let instructions = [];
  let needsManualReview = true;

  if (ingredientsStart !== -1 || instructionsStart !== -1) {
    const boundaries = [ingredientsStart, instructionsStart, otherStart, lines.length]
      .filter((n) => n !== -1)
      .sort((a, b) => a - b);

    if (ingredientsStart !== -1) {
      const end = boundaries.find((b) => b > ingredientsStart) ?? lines.length;
      ingredients = lines
        .slice(ingredientsStart + 1, end)
        .map((l) => l.trim())
        .filter(Boolean)
        .map(parseIngredientLine)
        .filter(Boolean);
    }

    if (instructionsStart !== -1) {
      const end = boundaries.find((b) => b > instructionsStart) ?? lines.length;
      instructions = splitInstructionBlock(lines.slice(instructionsStart + 1, end));
    }

    needsManualReview = ingredients.length === 0 || instructions.length === 0;
  } else {
    // No explicit headers: guess by line shape. Lines that look like a
    // quantity + ingredient go to ingredients, everything else that reads
    // like a sentence goes to instructions. Always flagged for review.
    const bodyLines = lines.slice(titleSearchEnd).map((l) => l.trim()).filter(Boolean);
    const guessedIngredients = [];
    const guessedInstructions = [];
    for (const line of bodyLines) {
      if (QTY_START_RE.test(line) && line.split(/\s+/).length <= 8) {
        guessedIngredients.push(line);
      } else {
        guessedInstructions.push(line);
      }
    }
    ingredients = guessedIngredients.map(parseIngredientLine).filter(Boolean);
    instructions = splitInstructionBlock(guessedInstructions);
  }

  return {
    title: title || null,
    description: null,
    image: null,
    author: null,
    servings: null,
    prepTime: null,
    cookTime: null,
    totalTime: null,
    ingredients,
    instructions,
    tags: [],
    nutrition: null,
    sourceUrl: null,
    sourceType: 'paste',
    rawText: text,
    needsManualReview,
  };
}

module.exports = { parsePastedText };
