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
| D8 | 29/11/2026 | Technique | Copier chaque observation avant de la stocker (bug de la librairie) | Actif |
| D9 | 29/11/2026 | Protocole | Cadre commun des baselines DQN et PPO (même budget, mêmes données) | Actif |
| D10 | 29/11/2026 | Analyse | Diagnostic des baselines : agents aveugles au marché → priorités E1, E3, E2 | Actif |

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

## D8 — Copier les observations (bug de gym-trading-env)

- **Constat** : l'observation renvoyée par l'env est une **vue** sur son tableau interne `_obs_array`, pas une copie. L'env réécrit ce tableau (position et position réelle) à chaque nouvel épisode. Test : une observation valait `[1, 1]` pour les deux features dynamiques ; après un `reset` et un pas, le **même objet** valait `[-1, -0,99]`.
- **Conséquence si on l'ignore** : le replay buffer de DQN se corrompt en silence. D'anciennes transitions changent de contenu après coup, et l'agent apprend sur des états qui n'ont jamais existé.
- **Décision** : `flat_obs` fait systématiquement une copie (`np.array(..., copy=True)`) avant tout stockage. Tous les agents passent par cette fonction.
- **Où** : `src/agents/common.py`.

## D9 — Cadre commun des baselines DQN et PPO

- **Décision** : les deux baselines sont les versions « vanilla » du cours, entraînées dans exactement le même cadre :
  - features de base du notebook fourni, **sans normalisation** ;
  - reward par défaut (log-rendement) ;
  - positions `[-1, 0, 0.5, 1, 2]` ;
  - 1 an de données et des épisodes d'un an complet ;
  - **160 000 pas** par run (environ 20 passages sur le train) ;
  - 3 seeds × 3 folds walk-forward, soit 9 runs par algorithme.
- **Pourquoi** : une baseline doit refléter le cours sans optimisation, sinon on ne peut pas mesurer ce que chaque changement apporte. Le même budget de pas pour les deux permet de les comparer équitablement.
- **Hyperparamètres** :
  - **DQN** : MLP 2×64, lr 1e-3, buffer 50k, batch 64, target toutes les 1 000 mises à jour, ε de 1 à 0,05 sur 50 % des pas, γ 0,99.
  - **PPO** : MLP 2×64 tanh partagé, lr 3e-4, rollouts de 2 048 pas, 10 epochs, batch 64, clip 0,2, entropie 0,01, GAE λ 0,95, γ 0,99.
- **Où** : `src/agents/dqn.py`, `src/agents/ppo.py`, `src/experiment.py`, notebooks 02 et 03.

## D10 — Diagnostic des baselines : les agents sont aveugles au marché

- **Résultats** (validation, moyenne sur 3 seeds, données réelles) :

  | Agent | fold1 | fold2 | fold3 | Moyenne | Trades / mois |
  | --- | --- | --- | --- | --- | --- |
  | Marché (Buy & Hold) | −1,6 % | −2,9 % | −15,7 % | −6,7 % | 1 |
  | Always Out | 0,0 % | 0,0 % | 0,0 % | 0,0 % | 0 |
  | Random | −16,1 % | −9,9 % | −11,4 % | −12,5 % | 584 |
  | **DQN (B1)** | −0,8 % | −0,6 % | +1,3 % | **0,0 %** | 3 |
  | **PPO (B2)** | +0,5 % | +1,7 % | +7,9 % | **+3,4 %** | 0,7 |

  À première vue, les deux agents battent le marché. **C'est trompeur.**
- **Constat 1 — une seule position pour tout le mois** : sur 17 des 18 runs, l'agent garde la même position au moins 99,4 % du temps (le 18e : 94 %). Il a appris une position fixe : short, hors marché, à moitié ou entièrement long selon la seed. Son résultat n'est donc que le signe de cette position multiplié par la direction du marché. Comme les 3 mois de validation baissent, une position short ou hors marché paraît bonne.
- **Constat 2 — la décision ne dépend pas de l'état du marché** : sur fold2, en fixant la position de départ, DQN choisit la même action dans 717 à 719 heures sur 719. Ses Q-values varient environ 5 fois moins entre états qu'entre actions (0,0002 contre 0,0005 à 0,0009). Pour PPO, la probabilité des actions varie environ 10 fois moins entre états qu'entre actions (0,01–0,02 contre 0,17–0,27).
- **Constat 3 — énorme variance entre seeds** : sur fold3, PPO fait −7,9 % (seed 0) ou +15,7 % (seeds 1 et 2). Pendant l'entraînement, le résultat de validation de DQN saute entre +15 % et −31 % d'une évaluation à l'autre, selon la position fixe du moment.
- **Constat 4 — le signal d'apprentissage est minuscule** :
  - DQN termine avec une loss de 3e-5 et un Q moyen de 0,09.
  - Le critic de PPO a une loss de 1e-5 à 1e-4.
  - L'entropie de PPO reste entre 0,33 et 1,19 après 160 000 pas (1,61 = politique aléatoire) : en entraînement, l'agent change encore de position 1 100 à 4 900 fois par an, et son dernier épisode d'entraînement fait entre −57 % et +12 %, surtout à cause des frais.
- **Interprétation** :
  - Les rewards horaires (~0,003) sont trop petits pour produire des gradients utiles.
  - Les features `open/high/low` valent toutes ≈ 1,00 ± 0,004, donc presque constantes pour le réseau, faute de normalisation.
  - Avec seulement 5 features sur une heure, l'état ne contient pas d'information exploitable sur la tendance.
  - Le seul « signal » appris est la tendance moyenne du train (−46 %), d'où le biais short ou hors marché, **dangereux pour le test (+21 %)**.
- **Décision (priorités de la phase 4)** :
  1. **E1** : mettre le reward à l'échelle (×100).
  2. **E3** : normaliser les features (z-score sur le train).
  3. **E2** : features multi-horizons (tendance, volatilité, momentum).
  4. Puis **E5** (épisodes courts) et **E7** (pénalité de trading), et **E16** (3 ans de train) pour corriger le biais baissier.
  
  Nouveau critère de succès : un agent n'est « meilleur » que s'il bat la baseline en moyenne sur les 3 folds **et** que ses positions changent avec le marché (pas une position fixe).
- **Pour la présentation** : c'est un excellent exemple de « résultat trompeur ». Les chiffres battent le marché, mais l'analyse du comportement montre qu'il n'y a pas de stratégie.
- **Où** : notebooks 02 et 03 (sections 4 à 6), `results/experiments_log.csv` (B1, B2), `results/runs/`.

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
