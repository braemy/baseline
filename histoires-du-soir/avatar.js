/* Avatars d'enfants dessinés en SVG (aucune image externe). */
(function (global) {
  'use strict';

  var SKINS = { s1: '#FFE0C7', s2: '#F2C29B', s3: '#C98E5F', s4: '#8A5A3C' };
  var HAIRS = { brun: '#5a3a26', noir: '#231d1f', blond: '#E9C66D', roux: '#C9582B', chatain: '#8D5B36' };
  var SHIRT = { girl: '#F59BB8', boy: '#7DB7F2' };

  function circle(cx, cy, r, fill) {
    return '<circle cx="' + cx + '" cy="' + cy + '" r="' + r + '" fill="' + fill + '"/>';
  }

  var uid = 0;
  function svg(c, size) {
    var id = 'cp' + (++uid);
    var skin = SKINS[c.skin] || SKINS.s1;
    var hair = HAIRS[c.hairColor] || HAIRS.brun;
    var shirt = SHIRT[c.gender] || SHIRT.girl;
    var style = c.hairStyle || 'short';
    var back = '', front = '', i;

    if (style === 'long') {
      back = '<path d="M23 54 Q20 20 50 19 Q80 20 77 54 L82 88 Q50 96 18 88Z" fill="' + hair + '"/>';
    } else if (style === 'curly') {
      var pts = [[24,44],[27,32],[36,23],[50,19],[64,23],[73,32],[76,44],[22,56],[78,56]];
      for (i = 0; i < pts.length; i++) back += circle(pts[i][0], pts[i][1], 11, hair);
    } else if (style === 'braids') {
      for (i = 0; i < 4; i++) {
        back += circle(25 - i * 0.5, 62 + i * 8, 5.5, hair);
        back += circle(75 + i * 0.5, 62 + i * 8, 5.5, hair);
      }
      back += circle(25, 93, 3.5, '#F59BB8') + circle(75, 93, 3.5, '#F59BB8');
    }

    // Frange / dessus de la tête
    if (style === 'curly') {
      front = '<path d="M27 46 Q30 28 50 28 Q70 28 73 46 Q64 36 50 36 Q36 36 27 46Z" fill="' + hair + '"/>';
      front += circle(36, 31, 7, hair) + circle(50, 27, 8, hair) + circle(64, 31, 7, hair);
    } else if (style === 'long') {
      front = '<path d="M26 50 Q24 22 50 22 Q76 22 74 50 Q66 34 56 33 Q44 40 26 50Z" fill="' + hair + '"/>';
    } else if (style === 'braids') {
      front = '<path d="M26 48 Q26 22 50 22 Q74 22 74 48 Q64 34 50 34 Q36 34 26 48Z" fill="' + hair + '"/>';
    } else {
      front = '<path d="M27 46 Q26 24 50 24 Q74 24 73 46 Q64 33 50 33 Q36 33 27 46Z" fill="' + hair + '"/>';
    }

    var body =
      '<path d="M16 104 Q50 64 84 104Z" fill="' + shirt + '"/>' +
      '<rect x="44" y="64" width="12" height="12" rx="4" fill="' + skin + '"/>' ;

    var face =
      circle(50, 50, 24, skin) +
      circle(41, 52, 2.8, '#2b2330') + circle(59, 52, 2.8, '#2b2330') +
      circle(41.9, 51.2, 0.9, '#fff') + circle(59.9, 51.2, 0.9, '#fff') +
      '<circle cx="35" cy="59" r="4" fill="#F59BA0" opacity=".45"/>' +
      '<circle cx="65" cy="59" r="4" fill="#F59BA0" opacity=".45"/>' +
      '<path d="M44 61 Q50 67 56 61" fill="none" stroke="#2b2330" stroke-width="2" stroke-linecap="round"/>';

    var s = size ? ' width="' + size + '" height="' + size + '"' : '';
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"' + s + ' role="img" aria-hidden="true">' +
      '<defs><clipPath id="' + id + '"><circle cx="50" cy="50" r="50"/></clipPath></defs>' +
      '<g clip-path="url(#' + id + ')"><rect width="100" height="100" fill="#EDE7FF"/>' +
      back + body + face + front + '</g></svg>';
  }

  global.Avatar = { svg: svg, SKINS: SKINS, HAIRS: HAIRS };
})(window);
