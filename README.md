# MouseMotionLab

MouseMotionLab collecte des flicks personnels à la fréquence native de la souris, conserve les
paquets Raw Input et entraîne un générateur conditionné par un endpoint. L’application présente
une scène FPS 3D locale : la génération fait tourner uniquement sa caméra et ne déplace jamais le
curseur système dans une autre application.

## Démarrage rapide

Prérequis : Windows x64, Python 3.13 et, pour l’entraînement accéléré, un GPU NVIDIA récent.
Le script installe si nécessaire le SDK .NET 10 et peut donc déclencher une demande UAC :

```powershell
.\scripts\bootstrap.ps1
.\scripts\build.ps1
```

Lancer ensuite directement `MouseMotionLab.exe` à la racine du dépôt (double-clic ou ligne de commande). Pour regénérer uniquement l’exécutable autonome, exécuter `.\scripts\publish-exe.ps1`.

Le bootstrap installe PyTorch 2.14.1 CUDA 13.0 lorsqu’un pilote NVIDIA est détecté. Sur la
machine actuelle, `torch.cuda.is_available()` reconnaît la GeForce RTX 3060 Ti.

## Collecter & Exercices 3D en situation réelle

1. Choisir explicitement la souris Raw Input — les autres périphériques sont ignorés.
2. Renseigner le DPI réel et le polling nominal.
3. Choisir un **Exercice d’entraînement 3D** (plus la difficulté `Normal / Précision / Rapide` et
   l’objectif `Infini / Chrono 60 s / Série 30 cibles`) :
   - **Flick libre (manuel)** : mode libre historique (armement manuel avant chaque flick).
   - **Gridshot (vitesse & rythme)** : 3 cibles moyennes enchaînées sans interruption.
   - **Sixshot (précision Fitts)** : 6 petites cibles à profondeurs variées imposant une vraie phase
     de décélération et de micro-correction.
   - **Micro-ajustements** : petites cibles proches du viseur (2°–11°).
   - **Cibles mobiles (interception)** : cibles en strafe avec changements de direction pour
     apprendre l’anticipation et le timing de clic.
   - **Target Switching 3D** : grands angles (25°–125°) et élévations variées avec indicateur
     hors-champ.
   - **Drill adaptatif (couverture)** : analyse ton dataset et place chaque cible dans les secteurs
     distance/direction les moins couverts.
4. Cliquer dans la scène 3D (le pointeur Windows est masqué et confiné), puis appuyer sur `Espace`
   (ou le raccourci configuré) pour lancer l’exercice ou armer en mode libre.
5. En mode exercice, **chaque clic gauche valide la cible et enchaîne automatiquement l’essai
   suivant** (en enregistrant taille de cible, erreur angulaire, vitesse cible, vitesse initiale de
   la main et temps de réaction). `Échap` arrête l’exercice puis libère la souris ; `Retour arrière`
   exclut le dernier essai.
6. Dans le panneau **Génération et replay sandbox**, tu peux choisir un style de tâche, un rayon de
   cible (°), le facteur `CFG` et cliquer sur **Rejouer sur cible 3D** pour visualiser le modèle
   sur une vraie cible dans la scène.

Le bouton `Plein écran` ou la touche `F11` transforme la scène en véritable surface de jeu et
masque les panneaux. Il faut terminer ou annuler l’essai courant avant de changer de mode. Quand
la souris est capturée, un premier `Échap` la libère ; un second quitte le plein écran.

La sensibilité de la souris est exprimée en `cm/360°` (distance physique pour un tour complet,
`28,8 cm/360°` par défaut soit `1,25 °/mm`). La conversion appliquée à chaque count est
`914,4 / (cm_par_360 × DPI)` (équivalent à `25,4 × (°/mm) / DPI`). Le FOV de la caméra suit la
convention horizontale 16:9 de Valorant (`103°` par défaut, soit `70,53°` vertical en projection
Hor+, réglable entre `50°` et `140°`). Le lacet est cyclique sur 360° et le pitch est limité à ±85°.

La liste représente les **interfaces souris HID**, pas nécessairement des souris physiques. Un
clavier analogique, un pavé tactile ou un récepteur peut donc apparaître. MouseMotionLab affiche
le nom produit signalé par le bus USB afin de les distinguer.

Chaque paquet conserve les counts Raw Input de la souris sélectionnée. La fréquence, l’intervalle
médian/maximal, les pauses supérieures à 8 ms, le backlog et les débordements sont calculés depuis
les timestamps QPC ; l’application n’invente pas de paquets immobiles entre deux rapports HID.
Les anciennes colonnes de position du pointeur Windows restent conservées pour compatibilité,
mais la caméra 3D et l’apprentissage utilisent exclusivement les counts bruts, comme un FPS en
Raw Input.

Le dataset est écrit dans `data/mousemotion.db`. Viser au moins 5 000 essais variés en direction
et distance ; le prétraitement avertit sous 2 000.

Les nouveaux essais ne modifient pas automatiquement le générateur : il faut relancer
`scripts\train-example.ps1` pour produire un nouvel artefact. Dans l’interface, **Baseline —
droite minimum-jerk** est volontairement lisse et rectiligne et n’utilise pas les trajectoires
apprises. **Diffusion — modèle entraîné** charge `artifacts/latest` et utilise le dataset.

## Préparer, entraîner et évaluer

Le script suivant enchaîne les trois étapes avec CUDA lorsqu’elle est disponible :

```powershell
.\scripts\train-example.ps1
```

Commandes équivalentes :

```powershell
.\.venv\Scripts\python.exe -m mousemotion.cli prepare `
  --db data\mousemotion.db --output prepared\default

.\.venv\Scripts\python.exe -m mousemotion.cli train `
  --prepared prepared\default --artifact artifacts\latest --device auto

.\.venv\Scripts\python.exe -m mousemotion.cli evaluate `
  --prepared prepared\default --artifact artifacts\latest `
  --output artifacts\latest-evaluation --device auto
```

Les poids d’inférence sont stockés en `safetensors`. L’artefact contient aussi les statistiques
de normalisation, le modèle de couverture k-NN, le hash du dataset, la configuration et les
courbes de loss.

## Entraîner sur Google Colab

Exécuter `scripts\export-colab.ps1` pour produire le notebook
`notebooks/MouseMotionLab-GPU.ipynb` et l'archive `artifacts/colab-export/mousemotion-colab-bundle.zip`.
L'export utilise l'API de backup SQLite pour inclure les données validées même si le collecteur
est ouvert. Il inclut seulement le code ML, son manifeste et une copie des captures.

Importer le notebook dans Colab, sélectionner un runtime GPU, puis exécuter les cellules dans
l'ordre. La cellule d'import demande l'archive ZIP. Les réglages incluent epochs, batch size,
learning rates, weight decay, EMA, seed et canaux du U-Net. Le notebook conserve le PyTorch CUDA
fourni par Colab et prend en charge Python 3.11 à 3.14.

Télécharger le modèle dès la fin : les fichiers du runtime Colab sont temporaires et le pipeline
ne permet pas encore de reprendre un entraînement interrompu. Extraire le dossier `model`
dans `artifacts/colab-model`, puis indiquer ce chemin dans l'application en mode Diffusion.
L'export doit être refait pour incorporer de nouvelles captures. Les splits par session et les
avertissements de couverture restent identiques au pipeline local.

## Générer

La baseline fonctionne avant tout entraînement :

```powershell
.\.venv\Scripts\python.exe -m mousemotion.cli generate `
  --dx 800 --dy -250 --dpi 800 --output-hz 1000 `
  --seed 42 --mode baseline --json-stdout
```

Après entraînement, remplacer `baseline` par `diffusion` et ajouter
`--artifact artifacts\latest`. Le JSON suit [le schéma v1](schemas/trajectory-v1.schema.json).
Pour chaque résultat, `sum(dx)` et `sum(dy)` correspondent exactement à l’endpoint demandé.
Une demande éloignée du dataset est générée mais porte un avertissement `out_of_distribution`.
Pour un petit dataset, le résidu est aussi limité à l’enveloppe géométrique observée afin
d’éviter une trajectoire anormalement bruitée, sans modifier l’endpoint demandé.

Pour intégrer le modèle dans un logiciel de mouvements de souris, consulter le
[guide d’intégration](docs/integration-modele.md) : unités, artefact, exemples Python/C#,
contrat JSON et ordonnancement du rejeu.

## Structure

- `src/MouseMotionLab.Capture` : WPF, Raw Input, scène FPS 3D et replay caméra sandbox.
- `src/MouseMotionLab.Core` : machine d’états, SQLite et contrats partagés.
- `ml` : préparation, diffusion, entraînement, génération et évaluation.
- `tests` et `ml/tests` : tests .NET et Python, dont un mini pipeline entraînement→génération.

Les détails des threads et du modèle sont dans [docs/architecture.md](docs/architecture.md), et
le stockage est décrit dans [docs/dataset.md](docs/dataset.md).
