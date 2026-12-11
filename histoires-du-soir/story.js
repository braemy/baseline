/* Moteur d'histoires hypnotiques pour enfants (français).
 *
 * Syntaxe des modèles de texte :
 *   <tu|vous>   -> choix selon 1 enfant (tu) ou 2 enfants (vous)
 *   ~fatigué~   -> accord de l'adjectif / participe (genre + nombre)
 *   {N}         -> prénom(s) : "Léa" ou "Léa et Tom"
 *
 * Tout fonctionne hors-ligne, sans serveur.
 */
(function (global) {
  'use strict';

  /* ---------- Accords ---------- */
  var SPECIAL = {
    fier: ['fier', 'fière', 'fiers', 'fières'],
    léger: ['léger', 'légère', 'légers', 'légères'],
    doux: ['doux', 'douce', 'doux', 'douces'],
    courageux: ['courageux', 'courageuse', 'courageux', 'courageuses'],
    heureux: ['heureux', 'heureuse', 'heureux', 'heureuses'],
    joyeux: ['joyeux', 'joyeuse', 'joyeux', 'joyeuses']
  };

  function agree(word, fem, plural) {
    if (SPECIAL[word]) {
      return SPECIAL[word][(fem ? 1 : 0) + (plural ? 2 : 0)];
    }
    var w = word;
    if (fem && !/e$/.test(w)) w += 'e';
    if (plural && !/[sx]$/.test(w)) w += 's';
    return w;
  }

  /* ---------- Description des héros ---------- */
  var HAIR_COLOR = {
    brun: { m: 'bruns', f: 'brunes' },
    noir: { m: 'noirs', f: 'noires' },
    blond: { m: 'blonds', f: 'blondes' },
    roux: { m: 'roux', f: 'rousses' },
    chatain: { m: 'châtains', f: 'châtaines' }
  };

  function describeChild(c) {
    var girl = c.gender === 'girl';
    var who = girl ? 'une petite fille' : 'un petit garçon';
    var col = HAIR_COLOR[c.hairColor] || HAIR_COLOR.brun;
    var hair;
    switch (c.hairStyle) {
      case 'long': hair = 'aux cheveux longs et ' + col.m; break;
      case 'curly': hair = 'aux cheveux bouclés et ' + col.m; break;
      case 'braids': hair = 'aux deux jolies tresses ' + col.f; break;
      default: hair = 'aux cheveux courts et ' + col.m;
    }
    return c.name + ', ' + who + ' ' + hair;
  }

  /* ---------- Catalogues d'activités ---------- */
  var DAY = [
    { id: 'ecole', emoji: '🏫', label: 'École',
      text: 'Ce matin, <tu es|vous êtes> ~allé~ à l\'école. <Tu as|Vous avez> retrouvé <tes|vos> copains, <tu as|vous avez> chanté et joué, et <tu as|vous avez> appris plein de choses. Dans <ton|votre> ventre, il y a encore cette jolie chaleur des enfants qui se sentent bien avec les autres.' },
    { id: 'piscine', emoji: '🏊', label: 'Piscine',
      text: '<Tu es|Vous êtes> ~allé~ à la piscine. L\'eau était tiède et douce. <Tu as|Vous avez> glissé, éclaboussé, flotté comme un petit poisson. Et <ton|votre> corps se souvient de cette eau qui berce, qui porte, qui apaise.' },
    { id: 'parc', emoji: '🛝', label: 'Parc / jeux',
      text: '<Tu as|Vous avez> couru au parc, grimpé, glissé sur le toboggan, et volé très haut sur la balançoire, les cheveux dans le vent. <Tes|Vos> jambes sont bien fatiguées, de cette bonne fatigue de ceux qui ont bien joué.' },
    { id: 'ski', emoji: '⛷️', label: 'Ski / neige',
      text: '<Tu es|Vous êtes> ~allé~ dans la neige blanche et brillante. <Tu as|Vous avez> glissé, tout doucement, ~entouré~ de montagnes, sous un grand ciel bleu. Maintenant la neige est silencieuse, et <ton|votre> corps glisse lui aussi, doucement, vers le sommeil.' },
    { id: 'plage', emoji: '🏖️', label: 'Plage',
      text: '<Tu es|Vous êtes> ~allé~ à la plage. Le sable était chaud sous <tes|vos> pieds, et les vagues faisaient « chhhh… chhhh… » en allant et venant. <Tu peux|Vous pouvez> encore entendre ce doux bruit de la mer qui berce.' },
    { id: 'velo', emoji: '🚲', label: 'Vélo / trottinette',
      text: '<Tu as|Vous avez> roulé, roulé, avec le vent frais sur <ton|votre> visage. <Tu étais|Vous étiez> ~fier~ de <toi|vous>, et <tu allais|vous alliez> de plus en plus vite, de plus en plus loin, puis tout doucement, tout doucement, <tu t\'es|vous vous êtes> arrêté.' },
    { id: 'zoo', emoji: '🦁', label: 'Animaux / zoo',
      text: '<Tu as|Vous avez> vu des animaux. Des grands, des petits, des rigolos. Certains dormaient déjà, enroulés au soleil, tout paisibles. Et <tu peux|vous pouvez> dormir aussi paisiblement qu\'eux.' },
    { id: 'foret', emoji: '🌳', label: 'Balade nature',
      text: '<Tu t\'es|Vous vous êtes> promené dans la forêt. Il y avait des feuilles qui craquent, des oiseaux qui chantent, une odeur de terre et de mousse. Tout était calme, et <tu te sentais|vous vous sentiez> bien.' },
    { id: 'fete', emoji: '🎂', label: 'Fête / copains',
      text: '<Tu as|Vous avez> fêté quelque chose avec <tes|vos> amis : des rires, des ballons, un bon gâteau. Les rires sont encore là, dans <ton|votre> cœur, comme de petites bulles dorées qui font du bien.' },
    { id: 'dessin', emoji: '🎨', label: 'Dessin / bricolage',
      text: '<Tu as|Vous avez> dessiné, colorié, collé, avec toutes les couleurs du monde. <Tu as|Vous avez> créé quelque chose de beau avec <tes|vos> deux mains, et <tu peux|vous pouvez> en être ~fier~.' },
    { id: 'maison', emoji: '🧸', label: 'Jeux à la maison',
      text: '<Tu as|Vous avez> joué à la maison avec <tes|vos> jouets préférés. <Tu as|Vous avez> construit, imaginé, inventé des histoires. À la maison, <tu es|vous êtes> en sécurité, et tout est à sa place.' },
    { id: 'voiture', emoji: '🚗', label: 'Sortie en voiture',
      text: '<Tu es|Vous êtes> ~parti~ en voiture, bien attaché dans <ton|votre> siège. La route défilait doucement, et <tu regardais|vous regardiez> par la fenêtre, bercé par le ronron du moteur.' }
  ];

  var EVENING = [
    { id: 'pizza', emoji: '🍕', label: 'Pizza',
      text: 'Ce soir, il y a eu une bonne pizza, chaude et dorée, avec du fromage qui fait de longs fils. <Tu as|Vous avez> bien mangé, et <ton|votre> ventre est tout content, tout rond et tout chaud.' },
    { id: 'crepes', emoji: '🥞', label: 'Crêpes',
      text: 'Ce soir, <tu as|vous avez> mangé des crêpes, douces et dorées, avec une odeur de vanille qui flotte encore. Un vrai petit bonheur, et <ton|votre> ventre est tout content, tout chaud.' },
    { id: 'repas', emoji: '🍝', label: 'Bon repas en famille',
      text: 'Ce soir, <tu as|vous avez> mangé un bon repas, tous ensemble autour de la table. Il y avait des voix qui se mêlent, de la chaleur, et ce bien-être d\'être avec ceux qu\'on aime.' },
    { id: 'grandsparents', emoji: '👵', label: 'Chez papi et mamie',
      text: 'Ce soir, <tu es|vous êtes> ~allé~ chez papi et mamie. Leur maison sent bon, leurs bras sont doux, et leurs yeux brillent quand ils <te|vous> regardent. <Tu sais|Vous savez> à quel point ils <t\'aiment|vous aiment>.' },
    { id: 'bain', emoji: '🛁', label: 'Bain',
      text: 'Ce soir, <tu as|vous avez> pris un bon bain chaud, plein de mousse et de bulles. L\'eau tiède a lavé toute la journée, et <ton|votre> corps est tout propre, tout léger, tout doux.' },
    { id: 'dessinanime', emoji: '📺', label: 'Dessin animé',
      text: 'Ce soir, <tu as|vous avez> regardé un dessin animé, bien blotti au creux du canapé, sous une couverture douce. Les couleurs dansaient, et <tu te sentais|vous vous sentiez> bien, au chaud.' },
    { id: 'jeux', emoji: '🎲', label: 'Jeux en famille',
      text: 'Ce soir, <tu as|vous avez> joué en famille. Il y a eu des rires, des « à moi ! », des « encore ! ». Et au fond, le plus beau, c\'était d\'être tous ensemble.' },
    { id: 'histoires', emoji: '📚', label: 'Câlins et pyjama',
      text: 'Ce soir, <tu as|vous avez> enfilé <ton|votre> pyjama tout doux, et il y a eu des câlins, de gros câlins, ceux qui entourent et qui réchauffent le cœur.' }
  ];

  var SAFE_PLACES = [
    'Au bas de l\'escalier, il y a un endroit magique, <ton|votre> endroit à <toi|vous>. C\'est une prairie douce, sous un ciel plein d\'étoiles. L\'herbe est tiède, et un petit lapin blanc veille près de <toi|vous>. Ici, tout est calme, tout est sûr.',
    'Au bas de l\'escalier, il y a un endroit magique, <ton|votre> endroit à <toi|vous>. C\'est un grand nuage blanc, doux comme un édredon. <Tu flottes|Vous flottez> tout doucement dans le ciel du soir, pendant qu\'une petite lune sourit au-dessus de <toi|vous>. Ici, tout est calme, tout est sûr.',
    'Au bas de l\'escalier, il y a un endroit magique, <ton|votre> endroit à <toi|vous>. C\'est une cabane au bord de la mer, avec des couvertures chaudes et le bruit doux des vagues. Un gentil ours géant veille près de <toi|vous>. Ici, tout est calme, tout est sûr.'
  ];

  /* ---------- Hasard ---------- */
  function pick(arr, rnd) { return arr[Math.floor(rnd() * arr.length)]; }

  /* ---------- Contenu de l'histoire ---------- */
  function buildSections(ctx, opts, rnd) {
    var S = [];
    var plural = ctx.children.length > 1;
    var heroes = ctx.children.map(describeChild).join(', et ');
    var who = plural ? 'ces deux enfants' : (ctx.children[0].gender === 'girl' ? 'cette petite fille' : 'ce petit garçon');

    // 1. Accueil
    S.push('Bonsoir {N}. Ce soir, je <vais te|vais vous> raconter une histoire douce, rien que pour <toi|vous>. <Installe-toi|Installez-vous> bien, au chaud… et <tu peux|vous pouvez> fermer les yeux, tout doucement.');

    // 2. Héros
    S.push('Il était une fois ' + heroes + '. Et <tu sais|vous savez> quoi ? ' + cap(who) + ', c\'est <toi|vous>.');

    // 3. Respiration
    S.push('On respire ensemble. <Prends|Prenez> une grande inspiration par le nez… comme pour sentir un bon gâteau… et <souffle|soufflez> doucement par la bouche… comme pour éteindre une bougie. Encore une fois. Très bien. À chaque souffle, <ton|votre> corps devient plus lourd, plus doux.');

    // 4. Corps
    S.push('<Tes|Vos> petits pieds se détendent, comme deux petits poissons qui s\'endorment. <Tes|Vos> jambes deviennent lourdes, lourdes, comme de la guimauve. <Ton|Votre> ventre monte et descend, comme un petit ballon. <Tes|Vos> bras sont tout mous, <ton|votre> visage se détend, et même <tes|vos> yeux deviennent lourds, lourds, lourds…');

    // 5. Journée
    var dayTxt = opts.day.map(function (a) { return a.text; });
    S.push('Et pendant que <tu te reposes|vous vous reposez>, <repense|repensez> à <ta|votre> journée.');
    dayTxt.forEach(function (t) { S.push(t); });
    if (!dayTxt.length) S.push('<Tu as|Vous avez> vécu une belle journée, avec ses moments joyeux, et ses moments plus difficiles.');

    // 6. Émotions
    if (opts.anger) {
      S.push('Aujourd\'hui, il y a eu de grosses émotions, des cris, des larmes. Ce n\'est pas grave. Les larmes lavent le cœur, comme la pluie lave les feuilles, et après la pluie, tout brille. La colère est un orage : elle gronde, puis elle s\'en va, et le ciel redevient bleu et calme. Ceux qui <t\'aiment|vous aiment> <t\'aiment|vous aiment> pareil quand <tu es|vous êtes> ~joyeux~, et quand <tu es|vous êtes> en colère. Toujours. Et demain est un jour tout neuf.');
    } else {
      S.push('Parfois, le cœur s\'agite comme un petit orage. C\'est normal, cela arrive à tous les enfants. Puis l\'orage s\'en va, et le ciel redevient bleu et calme. Et ceux qui <t\'aiment|vous aiment> <t\'aiment|vous aiment> toujours, toujours pareil.');
    }

    // 7. Soirée
    opts.evening.forEach(function (a) { S.push(a.text); });
    if (!opts.evening.length) S.push('Ce soir, <tu es|vous êtes> au chaud, <en sécurité|en sécurité>, et tout est calme autour de <toi|vous>.');

    // 8. Escalier + lieu sûr
    S.push('Maintenant, <tu descends|vous descendez> un escalier doux comme un nuage. À chaque marche, <tu deviens|vous devenez> plus ~calme~, plus ~détendu~. Dix… neuf… huit… sept… six… cinq… quatre… trois… deux… un… ' + pick(SAFE_PLACES, rnd));

    // 9. Renforcement
    S.push('Ici, <tu sais|vous savez> que <tu es|vous êtes> ~fort~, ~courageux~ et ~aimé~. Chaque jour, <tu apprends|vous apprenez> un peu mieux à <te calmer|vous calmer>. Quand la colère arrive, <tu poses|vous posez> une main sur <ton|votre> ventre et <tu respires|vous respirez> trois fois, comme un gentil dragon : la colère devient toute petite, comme une bulle qui s\'envole.');

    // 10. Sommeil
    S.push('<Ton|Votre> corps est prêt à dormir. <Tu vas|Vous allez> dormir profondément, paisiblement, toute la nuit. Si <tu te réveilles|vous vous réveillez> un petit peu, <tu sauras|vous saurez> que <tu es|vous êtes> en sécurité, que <tes|vos> parents sont tout près, et <tu te rendormiras|vous vous rendormirez> facilement. Et le matin, quand le soleil se lèvera, <tu te réveilleras|vous vous réveillerez> doucement, ~reposé~, ~plein~ d\'énergie, avec le sourire.');

    // 11. Fin
    S.push('Alors maintenant, <laisse|laissez> le sommeil venir… tout doucement… Je <t\'aime|vous aime> très fort. Bonne nuit {N}… et <fais|faites> de beaux rêves…');

    return S;
  }

  function cap(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

  /* ---------- Rendu ---------- */
  function render(text, ctx) {
    var names = ctx.children.map(function (c) { return c.name; }).join(' et ');
    var fem = ctx.children.every(function (c) { return c.gender === 'girl'; });
    var plural = ctx.children.length > 1;
    return text
      .replace(/\{N\}/g, names)
      .replace(/~([^~]+)~/g, function (_, w) { return agree(w, fem, plural); })
      .replace(/<([^<>|]*)\|([^<>]*)>/g, function (_, a, b) { return plural ? b : a; });
  }

  /* ---------- API publique ---------- */
  function generate(children, dayIds, eveningIds, options, rnd) {
    rnd = rnd || Math.random;
    options = options || {};
    var ctx = { children: children };
    var day = dayIds.map(function (id) { return byId(DAY, id); }).filter(Boolean);
    var evening = eveningIds.map(function (id) { return byId(EVENING, id); }).filter(Boolean);
    var sections = buildSections(ctx, { day: day, evening: evening, anger: !!options.anger }, rnd);
    var paragraphs = sections.map(function (s) { return render(s, ctx); });
    var words = paragraphs.join(' ').split(/\s+/).length;
    return { paragraphs: paragraphs, words: words, minutes: words / 130 };
  }

  function byId(arr, id) {
    for (var i = 0; i < arr.length; i++) if (arr[i].id === id) return arr[i];
    return null;
  }

  global.Story = { generate: generate, DAY: DAY, EVENING: EVENING, agree: agree };
})(typeof window !== 'undefined' ? window : globalThis);
