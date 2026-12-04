# Détection d'EPI sur chantier avec YOLO11 : entraînement et évaluation de la robustesse

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Karimbm-lab/yolo-ppe-reliability-study/blob/main/notebooks/evaluation.ipynb)

![Démo : détection du casque et du gilet sur une vidéo de chantier](docs/figures/demo.gif)

## Contexte

Dans le cadre de l'UE TER de mon master à l'Université Grenoble Alpes, j'ai entraîné un modèle YOLO11 qui détecte le port du casque et du gilet haute visibilité, destiné à une application de sécurité sur chantier. Le modèle atteint 0,908 de mAP50 en validation. Pour vérifier que ce score reflète ses performances réelles, je l'ai soumis à une évaluation rigoureuse : recherche de fuites de données, test sur un jeu externe, analyse détaillée des erreurs, puis amélioration sans réentraînement.

## Données et entraînement

J'ai construit le jeu de données à partir de deux datasets Roboflow, APD-Juru Selamat TA et PPE Violation. Je les ai filtrés pour ne garder que 4 classes (`helmet_on`, `helmet_off`, `vest_on`, `vest_off`), puis fusionnés : 8 667 images d'entraînement, 951 de validation et 507 de test.

Le modèle est un YOLO11s pré-entraîné sur COCO, que j'ai réentraîné pendant 20 epochs en 640 px sur un GPU A100 (`scripts/train.py`). Il obtient 0,908 de mAP50 en validation et 0,911 en test.

## Évaluation

**Fuite de données.** En comparant toutes les images avec un hash perceptuel (dHash), j'ai trouvé que 11 % des images de test étaient des quasi-copies d'images d'entraînement. Une fois ces images retirées, le score passe à 0,898 : la fuite existe, mais elle gonfle peu le résultat.

**Test sur un jeu externe.** Pour mesurer la généralisation, j'ai évalué le modèle sur Construction-PPE (Ultralytics), un dataset qu'il n'a jamais vu. J'ai d'abord vérifié qu'aucune image ne recoupait mes données, en combinant dHash et similarité CLIP. J'ai aussi corrigé un décalage entre les numéros de classes du dataset et la liste de noms fournie par Ultralytics, qui aurait faussé l'évaluation. Sur ce jeu, le score tombe à **0,629**.

**Analyse des erreurs.** En analysant chaque objet individuellement, la cause principale apparaît clairement : la taille. Les casques de Construction-PPE sont environ trois fois plus petits que ceux de mes données d'entraînement. Le modèle trouve 16 % des objets de moins de 16 px, contre 96 % au-delà de 64 px.

![Rappel selon la taille des objets](docs/figures/recall_by_size.png)

Pour identifier d'autres types d'erreurs sans tout inspecter à la main, j'ai extrait chaque objet, calculé sa représentation avec CLIP, puis regroupé les objets similaires avec K-means, selon l'approche de la méthode Domino. Le groupe le plus difficile réunit les personnes floues ou partiellement cachées, ratées dans 45 % des cas. Cette analyse a aussi montré qu'une partie des casques comptés comme ratés étaient en réalité détectés, avec une boîte qui englobe la tête : les deux datasets n'annotent pas les casques de la même façon.

## Amélioration sans réentraînement

Le problème venant des petits objets, j'ai comparé deux approches :

- augmenter la résolution d'entrée, jusqu'à 1920 px ;
- découper l'image en tuiles qui se chevauchent, puis fusionner les détections, selon le principe de SAHI.

Les deux donnent des gains proches. En 1920 px, le mAP50 remonte à **0,774** et le modèle retrouve 61 % des objets de moins de 16 px, au prix d'une inférence environ 4 fois plus lente.

![Résolution d'entrée et tuilage](docs/figures/tiling.png)

## Résultats

| Évaluation | mAP50 |
|---|---|
| Validation | 0,908 |
| Test sans quasi-copies | 0,898 |
| Construction-PPE (640 px) | 0,629 |
| Construction-PPE (1920 px, sans réentraînement) | 0,774 |

Les tableaux détaillés sont dans [`results/`](results). Le dernier chapitre du notebook recalcule les chiffres clés et vérifie qu'ils correspondent.

## Utilisation

La façon la plus simple : ouvrir le notebook dans Colab avec le bouton en haut, choisir un GPU et tout exécuter. Le jeu de données est reconstruit automatiquement à partir des versions exactes utilisées pour l'entraînement. Il faut seulement une [clé API Roboflow](https://app.roboflow.com/settings/api) gratuite.

En local :

```bash
pip install -e .
python scripts/prepare_data.py
python scripts/train.py
python scripts/demo_video.py --video chantier.mp4
```

Les poids du modèle (`yolo11s_chantier_epi.pt`) sont disponibles dans les [Releases](../../releases).

## Structure du dépôt

```
src/epi/                    code source (données, évaluation, analyse des erreurs, inférence)
notebooks/evaluation.ipynb  évaluation complète
scripts/                    préparation des données, entraînement, démo vidéo
results/                    résultats détaillés
```

## Perspectives

- Réentraîner en plus haute résolution, ou avec davantage de petits objets, et comparer avec l'approche sans réentraînement.
- Ajouter un second jeu externe pour régler les seuils sur l'un et mesurer sur l'autre.
- Passer d'une détection par boîte à une vérification par personne : « cet ouvrier porte-t-il son casque et son gilet ? »

## Crédits et licence

- Données d'entraînement : [APD-Juru Selamat TA](https://universe.roboflow.com/futureroom/apd-juru-selamat-ta) et [PPE Violation](https://universe.roboflow.com/conal-oliver/ppe-violation-9scnj) (Roboflow Universe)
- Jeu externe : [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (Ultralytics, CC BY 4.0)
- Outils : [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [CLIP](https://huggingface.co/openai/clip-vit-base-patch32), [Domino](https://arxiv.org/abs/2203.14960), [SAHI](https://github.com/obss/sahi)

Projet sous licence AGPL-3.0.
