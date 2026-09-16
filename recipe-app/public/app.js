const state = {
  recipes: [],
  tags: [],
  activeTag: null,
  searchTerm: '',
  editingId: null, // null = creating new
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(path, options) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.error || `Request failed (${res.status})`);
  }
  if (res.status === 204) return null;
  return res.json();
}

function ingredientLabel(ing) {
  if (typeof ing === 'string') return ing;
  return [ing.quantity, ing.unit, ing.name].filter(Boolean).join(' ');
}

// ---------- data loading ----------

async function loadTags() {
  state.tags = await api('/api/tags');
  renderTagBar();
}

async function loadRecipes() {
  const params = new URLSearchParams();
  if (state.searchTerm) params.set('q', state.searchTerm);
  if (state.activeTag) params.set('tag', state.activeTag);
  state.recipes = await api(`/api/recipes?${params.toString()}`);
  renderGrid();
}

// ---------- rendering ----------

function renderTagBar() {
  const bar = $('#tagBar');
  bar.innerHTML = '';
  state.tags.forEach((tag) => {
    const chip = document.createElement('button');
    chip.className = 'tag-chip' + (state.activeTag === tag ? ' active' : '');
    chip.textContent = tag;
    chip.onclick = () => {
      state.activeTag = state.activeTag === tag ? null : tag;
      loadRecipes();
      renderTagBar();
    };
    bar.appendChild(chip);
  });
}

function renderGrid() {
  const grid = $('#recipeGrid');
  const empty = $('#emptyState');
  grid.innerHTML = '';

  if (state.recipes.length === 0) {
    empty.classList.remove('hidden');
    return;
  }
  empty.classList.add('hidden');

  for (const recipe of state.recipes) {
    const card = document.createElement('article');
    card.className = 'recipe-card';
    card.onclick = () => openViewModal(recipe.id);

    const image = document.createElement('div');
    image.className = 'recipe-card-image';
    if (recipe.image) {
      image.style.backgroundImage = `url(${JSON.stringify(recipe.image).slice(1, -1)})`;
    } else {
      image.textContent = '🍽️';
    }

    const body = document.createElement('div');
    body.className = 'recipe-card-body';

    const title = document.createElement('div');
    title.className = 'recipe-card-title';
    const titleText = document.createElement('span');
    titleText.textContent = recipe.title;
    const star = document.createElement('button');
    star.className = 'favorite-star';
    star.textContent = recipe.favorite ? '★' : '☆';
    star.title = 'Toggle favorite';
    star.onclick = async (e) => {
      e.stopPropagation();
      await api(`/api/recipes/${recipe.id}`, {
        method: 'PATCH',
        body: JSON.stringify({ favorite: !recipe.favorite }),
      });
      loadRecipes();
    };
    title.append(titleText, star);

    const meta = document.createElement('div');
    meta.className = 'recipe-card-meta';
    const metaParts = [];
    if (recipe.totalTime) metaParts.push(`⏱ ${recipe.totalTime}`);
    else if (recipe.prepTime || recipe.cookTime) metaParts.push(`⏱ ${[recipe.prepTime, recipe.cookTime].filter(Boolean).join(' + ')}`);
    if (recipe.servings) metaParts.push(`🍽 ${recipe.servings}`);
    meta.textContent = metaParts.join('  ·  ');

    const tags = document.createElement('div');
    tags.className = 'recipe-card-tags';
    (recipe.tags || []).slice(0, 4).forEach((t) => {
      const chip = document.createElement('span');
      chip.className = 'tag-chip';
      chip.textContent = t;
      tags.appendChild(chip);
    });

    body.append(title, meta, tags);
    card.append(image, body);
    grid.appendChild(card);
  }
}

// ---------- add modal ----------

function openAddModal() {
  $('#addModal').classList.remove('hidden');
  $('#urlInput').value = '';
  $('#pasteInput').value = '';
  $('#urlError').classList.add('hidden');
}

function closeAddModal() {
  $('#addModal').classList.add('hidden');
}

function switchTab(tabName) {
  $$('.tab-btn').forEach((b) => b.classList.toggle('active', b.dataset.tab === tabName));
  $$('.tab-panel').forEach((p) => p.classList.toggle('hidden', p.dataset.panel !== tabName));
}

async function handleImportUrl() {
  const url = $('#urlInput').value.trim();
  const errEl = $('#urlError');
  errEl.classList.add('hidden');
  if (!url) return;

  const btn = $('#importUrlBtn');
  btn.disabled = true;
  btn.textContent = 'Fetching…';
  try {
    const draft = await api('/api/import/url', { method: 'POST', body: JSON.stringify({ url }) });
    closeAddModal();
    openEditor(draft, null);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove('hidden');
  } finally {
    btn.disabled = false;
    btn.textContent = 'Fetch';
  }
}

async function handleImportPaste() {
  const text = $('#pasteInput').value;
  if (!text.trim()) return;
  const draft = await api('/api/import/text', { method: 'POST', body: JSON.stringify({ text }) });
  closeAddModal();
  openEditor(draft, null);
}

function handleStartManual() {
  closeAddModal();
  openEditor({
    title: '', description: '', image: null, servings: '', prepTime: '', cookTime: '',
    ingredients: [], instructions: [], tags: [], sourceUrl: '', sourceType: 'manual',
  }, null);
}

// ---------- editor (create/edit) ----------

function openEditor(recipe, id) {
  state.editingId = id;
  $('#editorHeading').textContent = id ? 'Edit recipe' : 'Review & save recipe';
  $('#deleteRecipeBtn').classList.toggle('hidden', !id);

  const note = $('#editorNote');
  if (recipe.needsManualReview) {
    note.textContent = recipe.note || 'We could only partially parse this — please check the ingredients and steps below.';
    note.classList.remove('hidden');
  } else {
    note.classList.add('hidden');
  }

  $('#f-title').value = recipe.title || '';
  $('#f-servings').value = recipe.servings || '';
  $('#f-prepTime').value = recipe.prepTime || '';
  $('#f-cookTime').value = recipe.cookTime || '';
  $('#f-sourceUrl').value = recipe.sourceUrl || '';
  $('#f-tags').value = (recipe.tags || []).join(', ');
  $('#f-description').value = recipe.description || '';
  $('#f-ingredients').value = (recipe.ingredients || []).map(ingredientLabel).join('\n');
  $('#f-instructions').value = (recipe.instructions || []).join('\n');
  $('#f-notes').value = recipe.notes || '';

  $('#editModal').dataset.sourceType = recipe.sourceType || 'manual';
  $('#editModal').dataset.totalTime = recipe.totalTime || '';
  $('#editModal').dataset.image = recipe.image || '';
  $('#editModal').dataset.nutrition = recipe.nutrition ? JSON.stringify(recipe.nutrition) : '';

  $('#editModal').classList.remove('hidden');
}

function closeEditor() {
  $('#editModal').classList.add('hidden');
  state.editingId = null;
}

async function handleEditorSubmit(e) {
  e.preventDefault();
  const modal = $('#editModal');
  const payload = {
    title: $('#f-title').value.trim() || 'Untitled recipe',
    servings: $('#f-servings').value.trim() || null,
    prepTime: $('#f-prepTime').value.trim() || null,
    cookTime: $('#f-cookTime').value.trim() || null,
    totalTime: modal.dataset.totalTime || null,
    sourceUrl: $('#f-sourceUrl').value.trim() || null,
    sourceType: modal.dataset.sourceType || 'manual',
    tags: $('#f-tags').value.split(',').map((t) => t.trim()).filter(Boolean),
    description: $('#f-description').value.trim() || null,
    ingredients: $('#f-ingredients').value.split('\n').map((l) => l.trim()).filter(Boolean),
    instructions: $('#f-instructions').value.split('\n').map((l) => l.trim()).filter(Boolean),
    notes: $('#f-notes').value.trim() || null,
    image: modal.dataset.image || null,
    nutrition: modal.dataset.nutrition ? JSON.parse(modal.dataset.nutrition) : null,
  };

  if (state.editingId) {
    await api(`/api/recipes/${state.editingId}`, { method: 'PUT', body: JSON.stringify(payload) });
  } else {
    await api('/api/recipes', { method: 'POST', body: JSON.stringify(payload) });
  }
  closeEditor();
  await Promise.all([loadRecipes(), loadTags()]);
}

async function handleDeleteRecipe() {
  if (!state.editingId) return;
  if (!confirm('Delete this recipe? This cannot be undone.')) return;
  await api(`/api/recipes/${state.editingId}`, { method: 'DELETE' });
  closeEditor();
  await Promise.all([loadRecipes(), loadTags()]);
}

// ---------- view modal ----------

async function openViewModal(id) {
  const recipe = await api(`/api/recipes/${id}`);
  const content = $('#viewContent');

  const metaParts = [];
  if (recipe.servings) metaParts.push(`🍽 ${recipe.servings}`);
  if (recipe.prepTime) metaParts.push(`Prep: ${recipe.prepTime}`);
  if (recipe.cookTime) metaParts.push(`Cook: ${recipe.cookTime}`);
  if (recipe.totalTime) metaParts.push(`Total: ${recipe.totalTime}`);

  content.innerHTML = `
    <div class="view-header">
      ${recipe.image ? `<img src="${escapeAttr(recipe.image)}" alt="">` : ''}
      <div>
        <h2>${escapeHtml(recipe.title)}</h2>
        <div class="view-meta">${metaParts.map(escapeHtml).join(' &nbsp;·&nbsp; ')}</div>
        ${recipe.description ? `<p>${escapeHtml(recipe.description)}</p>` : ''}
        <div class="recipe-card-tags">${(recipe.tags || []).map((t) => `<span class="tag-chip">${escapeHtml(t)}</span>`).join('')}</div>
      </div>
    </div>
    <div class="view-columns">
      <div>
        <h3>Ingredients</h3>
        <ul>${(recipe.ingredients || []).map((i) => `<li>${escapeHtml(ingredientLabel(i))}</li>`).join('') || '<li><em>None recorded</em></li>'}</ul>
      </div>
      <div>
        <h3>Instructions</h3>
        <ol>${(recipe.instructions || []).map((s) => `<li>${escapeHtml(s)}</li>`).join('') || '<li><em>None recorded</em></li>'}</ol>
      </div>
    </div>
    ${recipe.notes ? `<h3>Notes</h3><p>${escapeHtml(recipe.notes)}</p>` : ''}
    ${recipe.sourceUrl ? `<p class="source-link">Source: <a href="${escapeAttr(recipe.sourceUrl)}" target="_blank" rel="noopener">${escapeHtml(recipe.sourceUrl)}</a></p>` : ''}
    <div class="view-footer">
      <button class="btn btn-primary" id="viewEditBtn">Edit</button>
      <button class="btn" id="viewCloseBtn">Close</button>
    </div>
  `;

  content.querySelector('#viewEditBtn').onclick = () => {
    closeViewModal();
    openEditor(recipe, recipe.id);
  };
  content.querySelector('#viewCloseBtn').onclick = closeViewModal;

  $('#viewModal').classList.remove('hidden');
}

function closeViewModal() {
  $('#viewModal').classList.add('hidden');
}

function escapeHtml(str) {
  return String(str ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}
function escapeAttr(str) { return escapeHtml(str); }

// ---------- wiring ----------

function init() {
  $('#addRecipeBtn').onclick = openAddModal;
  $$('[data-close-modal]').forEach((el) => (el.onclick = closeAddModal));
  $$('[data-close-editor]').forEach((el) => (el.onclick = closeEditor));
  $$('[data-close-view]').forEach((el) => (el.onclick = closeViewModal));

  $$('.tab-btn').forEach((btn) => (btn.onclick = () => switchTab(btn.dataset.tab)));
  $('#importUrlBtn').onclick = handleImportUrl;
  $('#importPasteBtn').onclick = handleImportPaste;
  $('#startManualBtn').onclick = handleStartManual;

  $('#editorForm').onsubmit = handleEditorSubmit;
  $('#deleteRecipeBtn').onclick = handleDeleteRecipe;

  let searchTimer;
  $('#searchInput').oninput = (e) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.searchTerm = e.target.value.trim();
      loadRecipes();
    }, 250);
  };

  [$('#addModal'), $('#editModal'), $('#viewModal')].forEach((modal) => {
    modal.addEventListener('click', (e) => {
      if (e.target === modal) modal.classList.add('hidden');
    });
  });

  loadRecipes();
  loadTags();
}

document.addEventListener('DOMContentLoaded', init);
