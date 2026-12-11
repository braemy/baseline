# Histoires du soir 🌙

PWA (installable sur iPhone) qui génère en français des histoires hypnotiques douces
(≈ 3-4 min de lecture) pour apaiser les enfants et favoriser le sommeil.

- Choix des personnages (fille/garçon, peau, cheveux), 1 ou 2 enfants
- Choix de la journée (école, piscine, ski…) et de la soirée (pizza, crêpes, grands-parents…)
- Histoire avec respiration, relaxation du corps, escalier, lieu sûr, renforcement positif,
  suggestions de sommeil jusqu'au matin, et passage de réassurance après les colères
- 100 % hors-ligne, aucune donnée envoyée : le texte est généré dans le navigateur (`story.js`)

## Lancer / tester
    cd histoires-du-soir && python3 -m http.server 8000   # puis http://localhost:8000

## Installer sur iPhone
Héberger le dossier en HTTPS (ex. GitHub Pages), ouvrir dans Safari →
Partager → « Sur l'écran d'accueil ».

Ajouter des activités : éditer les listes `DAY` / `EVENING` dans `story.js`.
