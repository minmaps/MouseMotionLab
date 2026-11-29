# Architecture technique

## Acquisition

`MouseMotionLab.Capture` utilise une fenêtre WPF pour l’interface et une fenêtre Win32
invisible, attachée à un thread dédié, pour `WM_INPUT`. L’inscription Raw Input reçoit les
notifications même si la file UI est occupée. Un garde applicatif accepte les paquets lorsque la
scène 3D possède la souris et uniquement si leur `hDevice` correspond à la souris choisie. La
caméra peut ainsi continuer à tourner en état `Idle`, tandis que la machine d’états ne conserve
les événements qu’entre l’armement et le clic terminal.

Chaque paquet est horodaté par `QueryPerformanceCounter`. Le thread natif ne dessine rien et
n’écrit jamais dans SQLite : il dépose les paquets dans une file bornée. La machine d’états
conserve au maximum 8 192 événements par essai ; un dépassement invalide explicitement l’essai.
L’écriture SQLite se fait ensuite dans une transaction sur un worker distinct.

États :

```text
Idle --Espace--> Armed --premier delta--> Recording --clic gauche--> Idle
                       \--clic sans delta--> Invalid
Armed/Recording --Échap--> Cancelled
Armed/Recording --focus perdu, déconnexion, débordement, fermeture--> Invalid
```

Un clic dans le `Viewport3D` sauvegarde le pointeur Windows, le masque et le confine à la scène.
Les deltas Raw Input sont agrégés entre deux frames WPF puis appliqués au lacet et au pitch de la
caméra ; le viseur est un overlay fixe. Le lacet boucle sur 360° et le pitch est borné à ±85°.
L’armement réinitialise seulement l’origine diagnostique du pointeur : il ne touche jamais à
l’orientation de caméra. Une lease unique restaure toujours le clip, la visibilité et la position
d’origine lors de `Échap`, d’une perte de focus, d’une déconnexion, d’une erreur ou de la fermeture.

## Exercices 3D et enchaînement

`TrainingExerciseEngine` (dans `MouseMotionLab.Core`) simule 6 exercices en plus du mode
**Flick libre** : **Gridshot**, **Sixshot**, **Micro-ajustements**, **Cibles mobiles**,
**Target Switching 3D** et **Drill adaptatif (couverture)**. `OpenGlTrainingSceneRenderer`
rend des sphères 3D éclairées (éclairage directionnel + halo Fresnel), des lignes/anneaux de
profondeur au sol et des ondes d’impact ; un indicateur directionnel signale les cibles hors-champ.

Pendant un exercice actif, chaque clic gauche évalue l’intersection rayon-sphère sur l’orientation
exacte de la caméra au paquet Raw Input du clic, enrichit l’essai avec le contexte complet
(`task_type`, rayon angulaire, erreur, vitesse cible, vitesse initiale de la main via
`RawVelocityTracker`, pitch initial, temps de réaction) et ré-arme immédiatement l’essai suivant
au même timestamp QPC pour capturer la continuité réelle.

## Représentation ML

Les événements originaux restent intacts dans SQLite. Le prétraitement :

1. filtre par défaut les tirs ratés d’exercice (`target_hit = 0`) tout en conservant les `free_flick`
   existants et les tirs réussis (`target_hit = 1`) ;
2. interpole la position cumulative sur une grille de 1 ms entre le premier mouvement et le clic ;
3. convertit les counts en millimètres avec le DPI déclaré ;
4. tourne la trajectoire, la vitesse cible et la vitesse initiale dans le repère longitudinal/latéral ;
5. soustrait une trajectoire minimum-jerk, divise le résidu par la distance et projette à somme nulle.

Le modèle de durée v2 est un réseau résiduel à mélange de cinq gaussiennes sur `log(duration_ms)`
conditionné par 13 variables physiques/contextuelles (distance, direction, taille de cible, indice de
difficulté de Fitts, vitesse cible, vitesse initiale, pitch, enchaînement) + embedding de tâche.
La trajectoire est générée par un U-Net 1D profond à 4 niveaux `(64, 128, 256, 256)` avec noyau 5,
canal de phase relative `t/L`, self-attention temporelle masquée au bottleneck, loss cinématique
composite (bruit + position cumulée + régularité de vitesse pondérées par SNR), *context dropout* et
*Classifier-Free Guidance* (CFG). Les artefacts v1 et les requêtes simples `(dx, dy, dpi)` restent
entièrement rétro-compatibles. Pendant chaque étape DDIM, le résidu est reprojeté à somme nulle afin
que l’endpoint final reste exact au count près.

L’artefact conserve également le domaine de distance/durée et les percentiles de tortuosité et
de déviation latérale du train. Une sortie diffusion dépassant le domaine est avertie ; un
résidu dépassant l’enveloppe géométrique réelle est réduit uniformément puis reprojeté, sans
changer la cible.

## Limite d’intégration

Le contrat public retourne uniquement des deltas et un clic logique. La fenêtre les rejoue sur
sa propre caméra 3D, à partir de l’orientation courante. Le projet ne contient ni `SendInput`, ni
hook, ni injection vers une autre application.

