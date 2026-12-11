(function () {
  'use strict';

  var MAX_DAY = 2, MAX_EVENING = 1;
  var KEY = 'hds.v1';
  var app = document.getElementById('app');

  var HAIR_LABEL = { brun: 'Brun', noir: 'Noir', blond: 'Blond', roux: 'Roux', chatain: 'Châtain' };
  var STYLE_LABEL = { short: 'Courts', long: 'Longs', curly: 'Bouclés', braids: 'Tresses' };

  function blank(n) { return { name: '', gender: n === 1 ? 'boy' : 'girl', skin: 's1', hairColor: n === 1 ? 'brun' : 'blond', hairStyle: n === 1 ? 'short' : 'long' }; }

  var saved = load();
  var S = {
    step: 0,
    kids: saved.kids || [blank(0), blank(1)],
    two: !!saved.two,
    day: [], evening: [], anger: false,
    fs: saved.fs || 1.35,
    story: null, here: -1, wake: false
  };
  var wakeLock = null;

  function load() { try { return JSON.parse(localStorage.getItem(KEY)) || {}; } catch (e) { return {}; } }
  function persist() { try { localStorage.setItem(KEY, JSON.stringify({ kids: S.kids, two: S.two, fs: S.fs })); } catch (e) {} }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function kids() { return S.two ? S.kids : [S.kids[0]]; }

  /* ---------- Vues ---------- */
  function dots() {
    var h = '<div class="dots">';
    for (var i = 0; i < 4; i++) h += '<i class="' + (i === S.step ? 'on' : '') + '"></i>';
    return h + '</div>';
  }

  function childEditor(i) {
    var c = S.kids[i];
    var h = '<section class="card" data-kid="' + i + '">' +
      '<div class="child-head"><div class="av">' + Avatar.svg(c, 76) + '</div>' +
      '<input type="text" data-act="name" data-i="' + i + '" placeholder="' + (i ? 'Prénom du 2e enfant' : 'Prénom') + '" value="' + esc(c.name) + '" maxlength="20" autocomplete="off" autocapitalize="words" enterkeyhint="done"></div>';
    h += '<div class="row">' +
      chip('gender', i, 'girl', '👧 Fille', c.gender === 'girl') + chip('gender', i, 'boy', '👦 Garçon', c.gender === 'boy') + '</div>';
    h += '<div class="lbl">Peau</div><div class="row">';
    Object.keys(Avatar.SKINS).forEach(function (k) {
      h += '<button class="sw ' + (c.skin === k ? 'on' : '') + '" style="background:' + Avatar.SKINS[k] + '" data-act="skin" data-i="' + i + '" data-v="' + k + '" aria-label="Couleur de peau"></button>';
    });
    h += '</div><div class="lbl">Couleur des cheveux</div><div class="row">';
    Object.keys(Avatar.HAIRS).forEach(function (k) {
      h += '<button class="sw ' + (c.hairColor === k ? 'on' : '') + '" style="background:' + Avatar.HAIRS[k] + '" data-act="hairColor" data-i="' + i + '" data-v="' + k + '" aria-label="' + HAIR_LABEL[k] + '"></button>';
    });
    h += '</div><div class="lbl">Coiffure</div><div class="row">';
    Object.keys(STYLE_LABEL).forEach(function (k) {
      var preview = Object.assign({}, c, { hairStyle: k });
      h += '<button class="style-btn ' + (c.hairStyle === k ? 'on' : '') + '" data-act="hairStyle" data-i="' + i + '" data-v="' + k + '" aria-label="' + STYLE_LABEL[k] + '">' + Avatar.svg(preview) + '</button>';
    });
    return h + '</div></section>';
  }
  function chip(act, i, v, label, on) {
    return '<button class="chip ' + (on ? 'on' : '') + '" data-act="' + act + '" data-i="' + i + '" data-v="' + v + '">' + label + '</button>';
  }

  function stepHeroes() {
    var h = '<div class="moon">🌙</div><h1>Histoires du soir</h1>' + dots() +
      '<h2>Qui écoute ce soir ?</h2><p class="sub">Crée le personnage de chaque enfant.</p>';
    h += childEditor(0);
    h += '<button class="chip toggle-two ' + (S.two ? 'on' : '') + '" data-act="two">' + (S.two ? '✓ ' : '+ ') + 'Deux enfants écoutent</button>';
    if (S.two) h += childEditor(1);
    var standalone = window.matchMedia('(display-mode: standalone)').matches || navigator.standalone;
    if (!standalone && /iphone|ipad/i.test(navigator.userAgent)) {
      h += '<p class="install">📲 Pour installer l\'app : touche le bouton <b>Partager</b> de Safari, puis <b>« Sur l\'écran d\'accueil »</b>.</p>';
    }
    return h;
  }

  function tiles(list, selected, max, title, sub) {
    var h = '<div class="moon">' + (title.icon) + '</div><h2>' + title.text + '</h2>' + dots() +
      '<p class="sub">' + sub + '</p><div class="grid">';
    list.forEach(function (a) {
      var on = selected.indexOf(a.id) >= 0;
      h += '<button class="tile ' + (on ? 'on' : '') + '" data-act="pick" data-id="' + a.id + '"><span class="e">' + a.emoji + '</span><span class="t">' + a.label + '</span></button>';
    });
    return h + '</div><p class="hint">' + selected.length + ' / ' + max + ' choisi' + (max > 1 ? 's' : '') + '</p>';
  }

  function stepDay() { return tiles(Story.DAY, S.day, MAX_DAY, { icon: '☀️', text: 'Que s\'est-il passé aujourd\'hui ?' }, 'Choisis jusqu\'à ' + MAX_DAY + ' moments de la journée.'); }
  function stepEvening() { return tiles(Story.EVENING, S.evening, MAX_EVENING, { icon: '🌆', text: 'Et ce soir ?' }, 'Choisis ce qui s\'est passé en soirée.'); }

  function stepFinal() {
    var h = '<div class="moon">✨</div><h2>Prêt pour l\'histoire ?</h2>' + dots();
    h += '<div class="summary">';
    kids().forEach(function (c) { h += '<span class="pill"><span class="av">' + Avatar.svg(c, 28) + '</span>' + esc(c.name) + '</span>'; });
    Story.DAY.concat(Story.EVENING).forEach(function (a) {
      if (S.day.indexOf(a.id) >= 0 || S.evening.indexOf(a.id) >= 0) h += '<span class="pill">' + a.emoji + ' ' + a.label + '</span>';
    });
    h += '</div>';
    h += '<button class="big-toggle ' + (S.anger ? 'on' : '') + '" data-act="anger"><span class="e">🌩️</span><span><b>Il y a eu de grosses colères aujourd\'hui</b><br><small>Ajoute un passage pour les rassurer et apaiser l\'orage.</small></span></button>';
    return h;
  }

  function bar() {
    var h = '<div class="bar">';
    if (S.step > 0) h += '<button class="btn ghost" data-act="back">←</button>';
    if (S.step < 3) h += '<button class="btn main" data-act="next"' + (S.step === 0 && !ready() ? ' disabled' : '') + '>Suivant →</button>';
    else h += '<button class="btn main" data-act="generate">✨ Raconter l\'histoire</button>';
    return h + '</div>';
  }
  function ready() { return kids().every(function (c) { return c.name.trim().length > 0; }); }

  function renderWizard() {
    document.body.classList.remove('reading');
    var body = [stepHeroes, stepDay, stepEvening, stepFinal][S.step]();
    app.innerHTML = body + bar();
    window.scrollTo(0, 0);
  }

  function renderStory() {
    document.body.classList.add('reading');
    var st = S.story, mins = Math.max(3, Math.round(st.minutes));
    var h = '<div class="reader-top"><button class="btn ghost" data-act="close">← Retour</button>' +
      '<button class="btn ghost" data-act="again">🔄 Autre version</button></div>' +
      '<p class="meta">Lecture lente · environ ' + mins + ' minutes</p>' +
      '<div class="reader-tools">' +
      '<button class="chip" data-act="fs" data-v="-1">A−</button><button class="chip" data-act="fs" data-v="1">A+</button>' +
      '<button class="chip ' + (S.wake ? 'on' : '') + '" data-act="wake">💡 Écran allumé</button></div>' +
      '<article class="story" style="--fs:' + S.fs + 'rem">';
    st.paragraphs.forEach(function (p, i) {
      h += '<p data-p="' + i + '" class="' + (i < S.here ? 'done' : i === S.here ? 'here' : '') + '">' + esc(p) + '</p>';
    });
    h += '</article><p class="dim-note">Touche un paragraphe pour marquer où tu en es.<br>Baisse la luminosité de l\'écran avant de lire. 🌙</p>';
    app.innerHTML = h;
    window.scrollTo(0, 0);
  }

  function render() { S.story ? renderStory() : renderWizard(); }

  /* ---------- Actions ---------- */
  function makeStory() {
    S.story = Story.generate(kids(), S.day, S.evening, { anger: S.anger });
    S.here = -1;
  }

  function setWake(on) {
    S.wake = on;
    if (!('wakeLock' in navigator)) { S.wake = false; return; }
    if (on) {
      navigator.wakeLock.request('screen').then(function (l) { wakeLock = l; }).catch(function () { S.wake = false; render(); });
    } else if (wakeLock) { wakeLock.release().catch(function () {}); wakeLock = null; }
  }
  document.addEventListener('visibilitychange', function () { if (document.visibilityState === 'visible' && S.wake && S.story) setWake(true); });

  app.addEventListener('input', function (e) {
    if (e.target.dataset.act !== 'name') return;
    var i = +e.target.dataset.i;
    S.kids[i].name = e.target.value;
    persist();
    var next = app.querySelector('[data-act="next"]');
    if (next) next.disabled = !ready();
  });

  app.addEventListener('click', function (e) {
    var p = e.target.closest('[data-p]');
    if (p && S.story) { S.here = +p.dataset.p; renderKeepScroll(); return; }
    var el = e.target.closest('[data-act]');
    if (!el || el.tagName === 'INPUT') return;
    var act = el.dataset.act, i = +el.dataset.i, v = el.dataset.v;
    switch (act) {
      case 'gender': S.kids[i].gender = v; persist(); renderKeepScroll(); return;
      case 'skin': case 'hairColor': case 'hairStyle': S.kids[i][act] = v; persist(); renderKeepScroll(); return;
      case 'two': S.two = !S.two; persist(); renderKeepScroll(); return;
      case 'pick':
        var list = S.step === 1 ? S.day : S.evening, max = S.step === 1 ? MAX_DAY : MAX_EVENING, id = el.dataset.id, k = list.indexOf(id);
        if (k >= 0) list.splice(k, 1); else { if (list.length >= max) list.shift(); list.push(id); }
        renderKeepScroll(); return;
      case 'anger': S.anger = !S.anger; renderKeepScroll(); return;
      case 'next': if (S.step < 3) { S.step++; render(); } return;
      case 'back': if (S.step > 0) { S.step--; render(); } return;
      case 'generate': makeStory(); render(); return;
      case 'again': makeStory(); render(); return;
      case 'close': setWake(false); S.story = null; S.step = 3; render(); return;
      case 'fs': S.fs = Math.min(2.2, Math.max(1.0, S.fs + (+v) * 0.15)); persist(); renderKeepScroll(); return;
      case 'wake': setWake(!S.wake); renderKeepScroll(); return;
    }
  });

  function renderKeepScroll() {
    var y = window.scrollY, active = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.act : null;
    render(); window.scrollTo(0, y);
  }

  /* ---------- Service worker ---------- */
  if ('serviceWorker' in navigator && location.protocol !== 'file:') {
    window.addEventListener('load', function () { navigator.serviceWorker.register('sw.js').catch(function () {}); });
  }

  render();
})();
