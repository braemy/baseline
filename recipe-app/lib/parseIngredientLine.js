const UNITS = [
  'cups?', 'tablespoons?', 'tbsp', 'teaspoons?', 'tsp', 'grams?', 'g', 'kilograms?', 'kg',
  'milliliters?', 'ml', 'liters?', 'l', 'ounces?', 'oz', 'pounds?', 'lbs?', 'lb',
  'cloves?', 'pinch(?:es)?', 'dash(?:es)?', 'slices?', 'cans?', 'packages?', 'pkg',
  'sticks?', 'bunch(?:es)?', 'heads?', 'sprigs?', 'stalks?', 'fillets?',
];
const UNIT_RE = new RegExp(`^(${UNITS.join('|')})\\.?$`, 'i');

// Matches a leading quantity: "1", "1.5", "1/2", "1 1/2", ranges like "1-2" or "1 to 2"
const QTY_RE = /^\s*(\d+\s+\d+\/\d+|\d+\/\d+|\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?(?:\s+to\s+\d+(?:\.\d+)?)?)\s*/i;

function parseIngredientLine(rawLine) {
  const raw = rawLine.trim().replace(/^[-*••]\s*/, '');
  if (!raw) return null;

  let rest = raw;
  let quantity = null;
  const qtyMatch = rest.match(QTY_RE);
  if (qtyMatch) {
    quantity = qtyMatch[1].trim();
    rest = rest.slice(qtyMatch[0].length).trim();
  }

  let unit = null;
  const words = rest.split(/\s+/);
  if (words.length && UNIT_RE.test(words[0])) {
    unit = words[0].replace(/\.$/, '');
    rest = words.slice(1).join(' ');
  }

  return {
    raw,
    quantity,
    unit,
    name: rest.trim() || raw,
  };
}

module.exports = { parseIngredientLine };
