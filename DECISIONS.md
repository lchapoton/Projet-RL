# Journal des décisions

Chaque choix de conception ou changement est noté ici avec **ce qu'on a observé**, **ce qu'on a décidé** et **pourquoi**. C'est la matière de la partie « Optimisation » (50 % de la note) et la réponse toute prête aux questions du jury.

Règle : on ajoute une entrée à chaque décision, sans réécrire les anciennes. Si une décision est remise en cause, on écrit une nouvelle entrée qui la remplace (« remplace D3 »).

| ID | Date | Sujet | Décision | Statut |
| --- | --- | --- | --- | --- |
| D1 | 29/11/2026 | Protocole | Validation = dernier mois avant le test ; test utilisé une seule fois | Actif, complété par D6 |
| D2 | 29/11/2026 | Données | Features 100 % causales, normalisation calculée sur le train uniquement | Actif |
| D3 | 29/11/2026 | Environnement | Position initiale 0 pour l'entraînement et la validation | Actif |
| D4 | 29/11/2026 | Technique | Annuler le « warnings → erreurs » de gym-trading-env | Actif |
| D5 | 29/11/2026 | Données | Durée d'entraînement configurable ; 1 an en baseline, 3 ans testé (E16) | Actif |
| D6 | 29/11/2026 | Protocole | Comparer les modèles sur 3 mois de validation (walk-forward) | Actif |
| D7 | 29/11/2026 | Analyse | Le nombre de trades est une métrique suivie à chaque run | Actif |

---

## D1 — Séparer validation et test

- **Constat** : la consigne fixe le test (17/08 → 16/09/2026) et classe les équipes dessus. Choisir un modèle ou un hyperparamètre en regardant le test reviendrait à sur-ajuster sur ce seul mois.
- **Décision** : le mois qui précède le test (17/07 → 16/08/2026) sert de validation. Le train va du début de la période jusqu'au 16/07/2026. Le test n'est lancé qu'une fois, pour générer `evaluation_results.csv`. Le modèle final est ré-entraîné sur train + validation (`ds.train_full`).
- **Où** : `src/config.py` (`VAL_START`), `src/data.py` (`load_dataset`).

## D2 — Features causales et normalisation sans fuite

- **Constat** : une feature qui utilise une information future, ou une normalisation calculée sur toute la période, donne des résultats trop optimistes qui ne se reproduisent pas sur le test.
- **Décision** : toutes les features n'utilisent que la bougie courante et les précédentes (rolling, ewm, shift positifs). La moyenne et l'écart-type de la normalisation sont calculés sur le train, puis appliqués tels quels à la validation et au test. Les 7 jours de « warm-up » avant le train servent seulement à remplir les fenêtres glissantes.
- **Où** : `src/data.py` (`add_base_features`, `add_extended_features`, `Normalizer`).

## D3 — Position initiale fixe pendant l'entraînement

- **Constat** : dans gym-trading-env, la position initiale est tirée au hasard par défaut (`initial_position="random"`). Sur la validation, Buy & Hold évalué 4 fois dans l'env du notebook donne un écart au marché de −0,01 %, 0,00 %, −0,02 % et −0,005 % : seuls les frais du premier trade changent selon la position de départ tirée. L'effet est petit, mais il rend deux runs identiques non comparables au centième près.
- **Décision** : `make_env` démarre à 0 (hors marché), pour que deux évaluations du même agent donnent exactement le même résultat. `make_official_eval_env` garde le comportement du notebook fourni pour le rendu final.
- **Où** : `src/envs.py`.

## D4 — Neutraliser le « warnings → erreurs » de la librairie

- **Constat** : `import gym_trading_env` exécute `warnings.filterwarnings("error")`. Dans le notebook 01, le simple tracé d'un graphique matplotlib a planté (`RuntimeError` puis `NotOneValueFound`), parce qu'un warning interne de matplotlib était devenu une erreur.
- **Décision** : `src/envs.py` sauvegarde les filtres de warnings avant l'import et les restaure juste après. On importe toujours l'env via `src.envs`, jamais `import gym_trading_env` directement.
- **Où** : `src/envs.py`, README.

## D5 — Le train et le test sont dans des régimes de marché opposés

- **Constat** (données réelles, notebook 01) :

  | Période | Rendement BTC | Volatilité horaire |
  | --- | --- | --- |
  | Train (17/08/2025 → 16/07/2026) | −45,6 % | 0,47 % |
  | Validation (17/07 → 16/08/2026) | −1,5 % | 0,27 % |
  | Test (17/08 → 16/09/2026) | +21,1 % | 0,45 % |

  Un agent entraîné sur une année de forte baisse risque d'apprendre à rester dehors ou à shorter, et de rater la hausse du test.
- **Décision** : la durée d'entraînement devient un paramètre (`load_dataset(train_years=...)`), ce que la consigne autorise tant que le train reste avant le test. La **baseline garde 1 an**, comme le notebook fourni, pour une comparaison propre. L'expérience **E16** compare 1, 2 et 3 ans de train, pour voir si un historique contenant aussi des phases de hausse généralise mieux.
- **Complément (notebook 01, section 6, données réelles)** : sur 3 ans, les deux années précédentes sont de fortes hausses.

  | Période | Rendement BTC | Volatilité horaire |
  | --- | --- | --- |
  | 17/08/2023 → 16/08/2024 | +106,0 % | 0,53 % |
  | 17/08/2024 → 16/08/2025 | +98,3 % | 0,50 % |
  | 17/08/2025 → 16/08/2026 | −46,4 % | 0,46 % |
  | Test | +21,1 % | 0,45 % |

  Avec 3 ans de train, l'agent voit deux années de hausse et une de baisse, au lieu d'une seule année de baisse.
- **Hypothèse à vérifier** : plus d'historique = plus de régimes vus = politique moins biaisée vers la baisse. Risque inverse : une politique trop biaisée vers la hausse (2 ans sur 3), ou des données anciennes moins représentatives du marché actuel. E16 tranchera sur les folds de validation, qui sont tous des mois de baisse : un agent qui reste performant dessus avec 3 ans de train n'est pas simplement « toujours long ».
- **Où** : `src/config.py` (`train_start_for`), `src/data.py` (`load_dataset`), notebook 01 section 6.

## D6 — Valider sur plusieurs mois

- **Constat** : un seul mois de validation est trop instable pour classer des modèles. Les 3 derniers mois avant le test sont très différents (données réelles) :

  | Fold | Mois de validation | Rendement BTC | Volatilité horaire |
  | --- | --- | --- | --- |
  | fold1 | 17/07 → 16/08/2026 | −1,5 % | 0,27 % |
  | fold2 | 17/06 → 16/07/2026 | −2,9 % | 0,47 % |
  | fold3 | 17/05 → 16/06/2026 | −15,7 % | 0,48 % |

  De plus, fold1 est un mois exceptionnellement calme (volatilité 0,27 %/h), alors que fold2 et fold3 (0,47 et 0,48 %/h) ressemblent au train et au test (0,47 et 0,45 %/h). Juger un modèle sur fold1 seul, c'est le juger sur un marché qui ne ressemble pas au test.
- **Décision** : `ds.walk_forward(n_folds=3)` crée 3 découpages. Pour chacun, on entraîne uniquement sur ce qui précède le mois de validation (aucun fold ne voit son futur), et la normalisation est recalculée sur le train du fold. Pour itérer vite, on utilise fold1 seul. Pour **retenir ou rejeter une expérience**, on compare la moyenne sur les 3 folds.
- **Coût** : 3 entraînements par configuration (×3 seeds). On réserve donc le walk-forward complet aux configurations candidates.
- **Où** : `src/data.py` (`Dataset.walk_forward`), notebook 01 section 7.

## D7 — Les frais pèsent lourd : suivre le nombre de trades

- **Constat** (validation, données réelles) :

  | Baseline | Rendement | Trades sur le mois |
  | --- | --- | --- |
  | Always Out | 0,0 % | 0 |
  | Buy & Hold | −1,6 % | 1 |
  | Random | −10,2 % ± 5,4 % (10 seeds) | ~590 |

  L'agent aléatoire perd environ 10 % en un mois alors que le marché ne baisse que de 1,5 %. L'écart vient surtout des frais et du levier : il change de position presque à chaque heure.
- **Décision** : `compute_metrics` renvoie `n_trades`, `turnover` et la répartition des positions, enregistrés à chaque run. Si les baselines DRL tradent beaucoup, l'expérience **E7** (pénalité de changement de position) devient prioritaire.
- **Où** : `src/evaluation.py`, `src/utils.py` (`log_experiment`).

---

## Modèle pour une nouvelle entrée

```markdown
## Dx — Titre court

- **Constat** : ce qu'on a observé, avec les chiffres et le run concerné (exp_id, seed).
- **Décision** : ce qu'on change.
- **Pourquoi** : le lien entre le constat et la décision (référence au cours si possible).
- **Résultat** : à compléter après l'expérience (gardé / rejeté, avec chiffres).
- **Où** : fichiers modifiés.
```
