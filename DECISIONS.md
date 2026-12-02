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
| D11 | 29/11/2026 | Protocole | Validation sur 6 mois (dont 2 haussiers) au lieu de 3 ; complète D6 | Actif |
| D12 | 29/11/2026 | Protocole | Optimisation par étapes : un changement à la fois sur une référence qui évolue | Actif |
| D13 | 29/11/2026 | Analyse | Phase 3 (6 hypothèses) + étape 1 : R1 = reward ×100 + normalisation | Actif |
| D14 | 30/11/2026 | Analyse | Étape 2 : R2 propre à chaque algo (PPO : features + sans levier ; DQN : pénalité de trading) | Actif |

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

## D11 — Valider sur 6 mois, dont des mois de hausse (complète D6)

- **Constat** : les 3 mois de validation de D6 **baissent tous** (−1,5 %, −2,9 %, −15,7 %). Le diagnostic D10 montre que les baselines apprennent une position fixe : sur ces 3 mois, une position short ou hors marché « gagne » mécaniquement. Choisir les modèles sur ces 3 mois favoriserait donc les politiques baissières, alors que le test monte (+21 %). Les 3 mois précédents sont différents :

  | Fold | Mois de validation | Rendement BTC | Volatilité horaire |
  | --- | --- | --- | --- |
  | fold4 | 17/04 → 16/05/2026 | +4,3 % | 0,34 % |
  | fold5 | 17/03 → 16/04/2026 | −0,2 % | 0,45 % |
  | fold6 | 17/02 → 16/03/2026 | +8,7 % | 0,58 % |

- **Décision** : on valide sur les **6 mois** qui précèdent le test (`n_folds=6`), soit 18 runs (6 mois × 3 seeds) par configuration. Le marché moyen sur ces 6 mois vaut −1,2 % (au lieu de −6,7 % sur 3 mois) : un agent bloqué sur une position ne peut plus gagner simplement grâce à la direction moyenne. Avec 1 an de données, le fold 6 n'a que 6 mois de train, ce qui est acceptable.
- **Coût** : `run_experiment(..., n_jobs=7)` lance les runs en parallèle (un cœur chacun, résultats identiques au mode séquentiel, vérifié). Un run de 160 000 pas prend ~1,3 min ; une configuration complète (18 runs) ~4 min.
- **Reproductibilité** : B1 et B2 ont été relancés sur les 6 folds avec ce protocole. Sur les folds 1-3, les chiffres diffèrent un peu de D10 (autre version de torch, autre nombre de threads) : en RL, le même seed ne donne pas le même résultat d'une machine à l'autre. On ne compare donc que des runs produits dans les mêmes conditions (journal commun, même machine).
- **Où** : `src/experiment.py` (`n_jobs`), `scripts/run_phase4.py` (`N_FOLDS = 6`).

## D12 — Plan d'optimisation par étapes

- **Constat** : certaines modifications n'ont de sens qu'une fois le signal rendu exploitable. Par exemple, une pénalité de trading (E7) s'ajoute à un reward qu'il faut d'abord mettre à l'échelle (E1), et des features supplémentaires (E2) sont inutiles si elles ne sont pas normalisées (E3). Tester chaque idée isolément sur la baseline brute mesurerait surtout du bruit.
- **Décision** : on avance par étapes. À chaque étape, chaque expérience change **une seule chose** par rapport à la même référence. Les changements qui améliorent la validation sont gardés et forment la référence suivante :
  - **R0** = baselines B1 / B2. Étape 1 : E1 (reward ×100), E3 (normalisation), E5 (épisodes de 720 h).
  - **R1** = R0 + changements gardés à l'étape 1. Étape 2 : état (E2, E4), actions (E6), reward (E7, E8), horizon (E9), durée de train (E16).
  - **R2** = R1 + changements gardés à l'étape 2. Étape 3 : réglages propres à chaque algorithme (E10-E14, E17) et bonus oracle / BC (E15).
  - **R3** = R2 + changements gardés à l'étape 3. On le confirme ensuite sur plus de seeds avant le rendu.
- **Critère pour garder un changement** : le gain moyen apparié (même mois, même seed) est positif et sort du bruit des seeds (t ≥ 1, voir `compare_experiments`). On regarde aussi que le Sharpe et le drawdown ne se dégradent pas, et que l'agent ne reste pas bloqué sur une position (part `stuck`, critère de D10). Les échecs sont notés avec leur explication.
- **Où** : `src/plan.py` (références et expériences), `scripts/run_phase4.py`, `src/utils.py` (`compare_experiments`), `notebooks/04b_experiments.ipynb`.

## D13 — Phase 3 : hypothèses, puis étape 1 de l'optimisation

- **Diagnostic sur 6 mois × 3 seeds** (`notebooks/04a_diagnostic.ipynb`, complète D10) :
  - 100 % des runs DQN et 89 % des runs PPO restent ≥ 95 % du temps sur une seule position. Le rendement réel est corrélé à 0,98 (DQN) et 0,93 (PPO) avec « position dominante × rendement du marché » : aucune stratégie.
  - Sur un mois de validation, l'argmax est la même action dans 99,7 % (DQN) à 100 % (PPO) des heures. Les Q-values de DQN varient de 0,0002 d'une heure à l'autre, contre 0,0012 d'une action à l'autre.
  - La position fixe dépend de la seed et du mois (short, hors marché, 0,5, long ou levier) ; en validation pendant l'entraînement, le rendement varie de 16 points en moyenne pour DQN (jusqu'à 56) sur la 2e moitié de l'entraînement.
  - Reward horaire : écart-type 4,7e-3, médiane |r| 2e-3. `open/high/low` ont un écart-type de 0,004 autour de 1.
  - En entraînement, le dernier épisode (1 an) fait 1 400 (DQN) à 2 800 (PPO) trades en médiane, pour −42 % et −13 % de rendement médian : l'exploration paie les frais.
- **Hypothèses** (tableau complet dans le notebook 04a, section 3) :
  - **H1** signal trop faible → E1 ; **H2** échelles des features → E3 ; **H3** un seul long épisode → E5 ;
  - **H4** pas d'information de tendance ni de mémoire → E2, E4 ;
  - **H5** levier, short et frais → E6, E7, E8 ; **H6** une seule année de baisse en train → E16, E6b.
- **Résultats de l'étape 1** (18 runs par ligne, gain apparié vs baseline) :

  | Algo | Expérience | Rendement moyen | Gain | t | Trades / mois | Bloqués |
  | --- | --- | --- | --- | --- | --- | --- |
  | DQN | B1 baseline | −2,2 % | — | — | 6 | 100 % |
  | DQN | E1 reward ×100 | −1,5 % | +0,7 pt | 0,2 | 133 | **17 %** |
  | DQN | E3 normalisation | −5,9 % | −3,7 pts | −1,5 | 101 | 39 % |
  | DQN | E5 épisodes 720 h | −0,7 % | +1,5 pt | 0,9 | 4 | 100 % |
  | PPO | B2 baseline | +0,9 % | — | — | 13 | 89 % |
  | PPO | E1 reward ×100 | −0,2 % | −1,0 pt | −1,1 | 14 | 89 % |
  | PPO | E3 normalisation | +3,1 % | +2,2 pts | 0,9 | 213 | **11 %** |
  | PPO | E5 épisodes 720 h | +0,6 % | −0,3 pt | −0,1 | 4 | 83 % |

- **Lecture** : aucun changement seul ne passe le seuil t ≥ 1 sur le rendement. En revanche, E1 (pour DQN) et E3 (pour PPO) corrigent le défaut diagnostiqué : les agents ne sont plus bloqués, leurs décisions dépendent enfin du marché. Ils se mettent alors à trader beaucoup (100 à 200 fois par mois), et les frais mangent le gain : c'est exactement ce que visent E7 (pénalité de trading) et E2/E4 (meilleur état). E5 ne change rien tant que l'agent est bloqué.
- **Décision** : **R1 = R0 + E1 + E3**. Les deux sont gardés malgré un rendement qui ne s'améliore pas encore : ils sont la condition pour que l'agent apprenne quelque chose (critère « non bloqué » de D10/D12), et chacun débloque un des deux algorithmes. E5 est rejeté sur R0 et re-testé sur R1 (E5r). Exception assumée au critère t ≥ 1 de D12, à expliquer en présentation.
- **Où** : `src/plan.py` (`REFERENCE_DELTAS["R1"]`), `results/experiments_log.csv` (B1, B2, E1, E3, E5).

## D14 — Étape 2 : état, actions, reward, horizon (vs R1)

- **Résultats** (18 runs par ligne, gain apparié vs R1 ; en gras, les changements gardés) :

  | Expérience | DQN gain | t | DQN Sharpe | DQN trades | PPO gain | t | PPO Sharpe | PPO trades |
  | --- | --- | --- | --- | --- | --- | --- | --- | --- |
  | R1 (référence) | +0,7 % (niveau) | — | −0,33 | 413 | −0,3 % (niveau) | — | −0,50 | 229 |
  | E2 features multi-horizons | −0,7 | −0,1 | −0,57 | 182 | **+6,1** | **1,9** | 1,77 | 104 |
  | E4a mémoire 12 h | −8,0 | −1,9 | −1,86 | 478 | −3,2 | −1,4 | −1,29 | 412 |
  | E4b mémoire 24 h | −13,4 | −2,9 | −2,92 | 482 | −4,5 | −1,8 | −1,60 | 456 |
  | E5r épisodes 720 h | −3,7 | −0,7 | −1,46 | 414 | −1,9 | −0,9 | −0,94 | 232 |
  | E6a positions [−1, 0, 1] | −0,8 | −0,2 | −0,32 | 371 | **+3,1** | **1,2** | 0,71 | 154 |
  | E6b long only [0, 1] | −0,2 | −0,1 | −0,36 | 328 | +1,4 | 0,9 | 0,10 | 70 |
  | E7a pénalité trading 0,05 | −4,6 | −0,9 | −1,41 | 369 | +2,0 | 0,8 | 1,45 | 49 |
  | E7b pénalité trading 0,2 | **+3,6** | **0,9** | 0,71 | 187 | −3,5 | −1,6 | −0,03 | 2 |
  | E8a pénalité drawdown | −4,5 | −1,0 | −0,86 | 448 | −0,6 | −0,2 | −0,13 | 20 |
  | E8b moyenne-variance | +1,2 | 0,3 | −0,09 | 462 | +0,9 | 0,4 | 0,31 | 107 |
  | E9a γ = 0,9 | −0,9 | −0,2 | −0,33 | 422 | +2,2 | 0,9 | 0,16 | 213 |
  | E9b γ = 0,95 | −3,6 | −1,1 | −0,93 | 435 | −1,0 | −0,4 | −0,76 | 218 |
  | E16 3 ans de train | −5,4 | −1,3 | −1,61 | 345 | −3,3 | −1,6 | −0,70 | 277 |

- **Ce qui marche** :
  - **PPO + features multi-horizons (E2)** : +6,1 points, Sharpe de −0,50 à 1,77, deux fois moins de trades. Confirme H4 : avec une information de tendance et de volatilité, la politique a quelque chose à exploiter.
  - **PPO sans levier (E6a)** : +3,1 points, gagne 14 runs sur 18 (78 %), drawdown réduit. Confirme H5 : la position ×2 amplifie surtout le bruit et les frais.
  - **DQN + forte pénalité de trading (E7b)** : trades divisés par 2, Sharpe de −0,33 à 0,71, gagne 67 % des runs. t = 0,94, juste sous le seuil : gardé, en le signalant (même logique que D13 : le changement corrige un défaut diagnostiqué, l'overtrading).
- **Ce qui ne marche pas, et pourquoi** :
  - **Mémoire (E4a/E4b)** : le pire résultat de l'étape, pour les deux algos. 53 et 101 entrées pour ~8 000 heures de train : le réseau apprend le bruit des heures passées (sur-apprentissage), et trade encore plus. L'information utile du passé est mieux résumée par quelques indicateurs (E2) que par l'historique brut.
  - **3 ans de train (E16)** : rejette H6. Plus d'historique dégrade les deux algos. Les régimes de 2023-2025 (fortes hausses) ne ressemblent pas aux mois de validation ; la non-stationnarité l'emporte sur la quantité de données.
  - **Épisodes de 720 h (E5r)** : toujours sans effet, voire négatif. L'agent voit déjà ~20 fois chaque heure du train ; changer le découpage n'apporte pas de diversité réelle.
  - **Pénalités de risque (E8a/E8b)** : PPO se fige (94 % de runs bloqués avec la pénalité de drawdown) : rester dehors annule la pénalité. E8b réduit fortement le drawdown de PPO (2,9 % contre 12 %) mais sans gain de rendement.
  - **Le même changement n'a pas le même effet selon l'algo** : la pénalité 0,2 aide DQN mais fige PPO (2 trades par mois, 100 % bloqués) ; à 0,05, c'est l'inverse. Les features E2 aident PPO mais pas DQN. PPO apprend une politique stochastique et lisse ; DQN prend l'argmax de Q-values bruitées et a besoin d'un frein plus fort au trading.
- **Décision** : les références deviennent propres à chaque algorithme.
  - **R2 (PPO)** = R1 + E2 + E6a. Leur combinaison est vérifiée par le run R2 lui-même.
  - **R2 (DQN)** = R1 + E7b.
- **Où** : `src/plan.py` (`REFERENCE_DELTAS["R2"]`, références par algo), `scripts/run_phase4.py`, `src/data.py` (warm-up allongé pour les features décalées).

## D15 — Étape 3 : réglages propres à chaque algorithme, confirmation sur 5 seeds, R3

- **Constat (étape 3, 18 runs, vs R2)** : gain apparié en points de rendement, t, Sharpe, trades / mois.

  | Expérience | DQN gain | t | Sharpe | trades | PPO gain | t | Sharpe | trades |
  |---|---|---|---|---|---|---|---|---|
  | R2 (référence) | 4,3 % | | 0,71 | 187 | 1,0 % | | 0,18 | 92 |
  | E10 Double DQN | −3,0 | −0,7 | −0,25 | 169 | | | | |
  | E11 PER | −1,3 | −0,2 | 0,00 | 206 | | | | |
  | E10 + E11 | −9,4 | **−2,7** | −1,16 | 206 | | | | |
  | E12a entropie 0 | | | | | −2,0 | −1,2 | −0,37 | 93 |
  | E12b entropie 0,05 | | | | | +1,5 | 0,7 | 1,12 | 123 |
  | E13a GAE λ 0,9 | | | | | +2,4 | 1,0 | 0,91 | 114 |
  | E13b GAE λ 0,99 | | | | | −3,2 | −1,3 | −0,68 | 69 |
  | E14a réseau 2×128 | −2,6 | −0,7 | 0,08 | 233 | +2,5 | 0,8 | 1,08 | 120 |
  | E14b réseau 3×256 | −5,8 | −1,2 | −0,54 | 348 | +4,3 | 1,0 | 1,28 | 200 |
  | E14c dropout 0,1 | +1,7 | 0,4 | **0,95** | **91** | +2,6 | **1,2** | 1,13 | **53** |
  | E17a clip 0,1 | | | | | +0,7 | 0,3 | 0,33 | 106 |
  | E17b rollouts 4 096 | | | | | +0,1 | 0,1 | 0,31 | 109 |
  | E15b PPO pré-entraîné sur l'oracle | | | | | +2,0 | 0,8 | 0,71 | 96 |
  | E15a Behavior Cloning (oracle) | | | | | 0,4 % en absolu, Sharpe 0,12, 32 trades | | | |

- **Lecture** :
  - **Les améliorations « classiques » de DQN n'aident pas ici.** Double DQN et PER corrigent des problèmes (sur-estimation, transitions rares) qui ne sont pas le facteur limitant : le signal est très bruité, et PER sur-échantillonne justement les grosses erreurs TD, c'est-à-dire le bruit. Les deux ensemble sont nettement pires (t = −2,7).
  - **Plus de capacité = plus de trading.** Les gros réseaux tradent 2 fois plus (DQN 348 trades/mois) ; le gain apparent de PPO 3×256 vient avec un écart-type qui double.
  - **Le dropout est le seul changement utile pour les deux algos** : il régularise (le train est une seule année, différente des mois de validation), divise les trades par 2 et améliore le Sharpe. Cohérent avec D14 : le problème principal est le sur-apprentissage du train, pas le sous-apprentissage.
  - **Bonus offline RL (E15)** : imiter l'oracle a posteriori donne un agent très sobre (32 trades/mois) mais sans gain ; le pré-entraînement de PPO sur l'oracle donne +2 points, dans le bruit. L'oracle est trop « parfait » : ses décisions dépendent du futur, que les features ne prédisent que faiblement.
- **Confirmation sur 5 seeds × 6 mois = 30 runs** (identifiants C*, pour ne pas mélanger avec les runs à 3 seeds) :

  | Candidat | moyenne | std | t vs témoin | Sharpe | drawdown | trades |
  |---|---|---|---|---|---|---|
  | C0p R2 PPO (témoin) | 3,0 % | 8,8 | | 0,82 | 9,7 % | 92 |
  | **C1p R2 + dropout** | **3,1 %** | 8,7 | 0,0 | **0,98** | 9,5 % | **52** |
  | C2p R2 + dropout + 3×256 | 3,0 % | 10,5 | 0,0 | 0,69 | 9,4 % | 65 |
  | C3p E2 seul (levier gardé) + dropout | 0,5 % | 10,6 | −1,1 | 0,48 | 10,8 % | 77 |
  | C4p E2 seul (témoin) | 3,5 % | 14,3 | 0,2 | 1,05 | 12,2 % | 103 |
  | C0d R2 DQN (témoin) | 2,6 % | 16,7 | | 0,33 | 17,1 % | 184 |
  | **C1d R2 DQN + dropout** | **6,0 %** | 13,9 | 0,95 | **0,93** | 14,2 % | **89** |

  - Avec 3 seeds, R2 PPO semblait bien pire que E2 seul (1,0 % contre 5,9 %). Avec 5 seeds, l'écart disparaît (3,0 % contre 3,5 %, t = 0,2) et R2 a 40 % de volatilité en moins : **c'était du bruit de seeds**. Leçon : 3 seeds suffisent pour éliminer les mauvaises idées, pas pour départager des configurations proches.
  - Le gain de rendement de PPO 3×256 (E14b) ne se confirme pas.
- **Décision** : **R3 = R2 + dropout 0,1** pour les deux algorithmes (`REFERENCE_DELTAS["R3"]`, runs C1d / C1p). Pour PPO le critère t ≥ 1 n'est pas atteint sur le rendement, mais le dropout est gardé car il améliore le Sharpe et réduit les trades de 44 % à rendement égal (moins exposé aux frais sur un mois inconnu).
- **Où** : `src/plan.py` (E10-E17, C0p-C1d, R3), `src/agents/dqn.py` (PER, dropout), `src/agents/ppo.py` (dropout, pré-entraînement), `src/agents/bc.py` (oracle, BC), `notebooks/04b_experiments.ipynb`.

## D16 — Choix final : PPO R3, ensemble de 5 seeds ré-entraîné sur train + validation

- **Constat (30 runs appariés, R3)** :

  | | moyenne | médiane | pire run | bat Buy & Hold | runs perdants | Sharpe | drawdown |
  |---|---|---|---|---|---|---|---|
  | DQN R3 | 6,0 % | 1,8 % | −19,5 % | 50 % | 43 % | 0,93 | 14,2 % |
  | **PPO R3** | 3,1 % | 2,0 % | −19,3 % | **67 %** | **27 %** | 0,98 | **9,5 %** |

  Écart DQN − PPO : +2,9 points, t = 0,87, DQN gagne 50 % des paires : pas significatif. Le surplus de DQN vient surtout du mois de krach (fold 3 : +20,7 % en moyenne grâce au short) ; sans ce mois, PPO fait mieux (5,3 % contre 3,1 %).
- **Décision** : **PPO R3** pour l'évaluation finale : rendement médian identique, mais plus régulier (bat le marché 2 mois sur 3, moitié moins de runs perdants), drawdown plus faible, moitié moins de trades, et sans levier (positions [−1, 0, 1]). Sur un seul mois de test inconnu, on privilégie la régularité à la moyenne.
- **Entraînement final** (`scripts/final_train.py`) :
  - ré-entraînement sur **train + validation** (17/08/2025 → 16/08/2026), normalisation recalculée sur ces données uniquement ; le test n'est jamais vu avant l'évaluation ;
  - **5 seeds combinées en ensemble** (moyenne des probabilités d'action) : l'écart-type entre seeds est du même ordre que le rendement moyen (D15), choisir « la meilleure seed » serait choisir de la chance ; l'ensemble réduit cette variance sans regarder le test ;
  - même budget que les expériences (160 000 pas par seed) ;
  - une seule exécution de `evaluate_agent` (copie exacte du notebook fourni) sur l'env de test configuré comme dans le notebook → `eval/evaluation_results.csv`.
- **Vérification** : `python scripts/final_train.py --dry-run` refait tout le pipeline en entraînant sur le train seul et en évaluant sur la validation (`eval/dry_run_results.csv`).
- **Où** : `scripts/final_train.py`, `src/plan.py` (R3).

## D17 — Résultat du test officiel et analyse post-test sur un nouveau mois jamais vu

- **Résultat officiel (inchangé, c'est celui du projet)** : PPO R3, ensemble de 5 seeds, test 17/08 → 16/09/2026 :
  **−17,5 %** contre **+21,1 %** pour Buy & Hold (`eval/evaluation_results.csv`). L'agent est resté 60 % du temps
  hors marché et 35 % short pendant une forte hausse. C'est le risque identifié dès D5 : train d'un an en baisse
  (−35 %), et des mois de validation plats ou baissiers, qui ne pouvaient pas récompenser un agent capable de suivre une hausse.
  Conformément à D1, ce fichier n'est pas modifié et aucun modèle n'est re-choisi sur ce mois.
- **Pourquoi une analyse post-test** : comprendre si l'échec vient de la méthode ou du régime de marché, sans
  choisir sur le test officiel. On utilise des données que personne n'avait regardées : **17/09 → 01/12/2026**
  (« nouveau test », −21,9 % pour le marché : +6,9 %, puis −20,5 %, puis −7,8 % sur un demi-mois).
- **Protocole** (`scripts/post_test_scenarios.py`, scénarios SA/SB/SC de `src/plan.py`) :
  - tout est décalé d'un mois : les 6 mois de validation finissent le 17/09/2026, le mois du test officiel (en hausse) devient le fold 1 ;
  - trois scénarios fixés à l'avance : **A** = même recette (1 an de train) ; **B** = 2 ans de train, choisis parce qu'ils contiennent
    des hausses, des stagnations et des baisses (+32 %, 10 mois en hausse, 8 plats, 6 en baisse ; 1 an = −35 %, 3 ans = +188 %) ;
    **C** = B en long only ; plus **A0** = le modèle rendu rejoué tel quel ;
  - choix sur la validation, **écrit et commité avant de lancer le nouveau test** (`eval/post_test/validation_choice.md`, commit 3ef3b0e) ;
  - les quatre scénarios sont évalués une fois et tous rapportés.
- **Validation (30 runs)** : A +0,1 % ; B −1,9 % (t = −1,1) ; C −1,5 % (t = −0,9) → **A choisi**. C corrige le mois en hausse
  (+0,5 % contre −16 % pour A) mais perd sur le mois de krach (−12,6 %).
- **Nouveau test (ensemble de 5 seeds, position initiale 0)** :

  | Scénario | nouveau test | 17/09-17/10 (+6,9 %) | 17/10-17/11 (−20,5 %) | 17/11-01/12 (−7,8 %) | Sharpe | drawdown | trades |
  |---|---|---|---|---|---|---|---|
  | Buy & Hold | −21,9 % | | | | | | |
  | A0 modèle rendu | +14,7 % | −6,0 % | +8,1 % | +12,8 % | 1,96 | 13,7 % | 153 |
  | **A (choisi)** | **+38,0 %** | +1,8 % | +13,5 % | +19,4 % | 4,92 | 5,5 % | 141 |
  | B 2 ans | −5,9 % | +4,8 % | −10,6 % | +0,8 % | −0,82 | 25,5 % | 176 |
  | C 2 ans long only | −7,7 % | +2,1 % | −10,6 % | +1,5 % | −1,15 | 22,5 % | 129 |

  `evaluate_agent` (10 épisodes, position initiale aléatoire) donne les mêmes chiffres à 0,1 point près (`eval/post_test/*_results.csv`).
- **Lecture** :
  - **La sélection sur validation tient hors échantillon** : l'ordre prédit (A devant B et C) se retrouve sur le nouveau test.
  - **Un train « équilibré » ne règle pas le problème** : B et C perdent moins que le marché mais perdent de l'argent ; comme E16,
    ajouter de l'historique ancien (2024-2025, haussier) dégrade l'agent sur les mois récents. La non-stationnarité l'emporte.
  - **L'agent est un agent de marché baissier** : il gagne quand le BTC baisse (short / hors marché) et rate les hausses
    (le mois +6,9 % : −6,0 % pour A0, +1,8 % pour A). Le test officiel (+21 %) était le pire cas pour lui ; le nouveau test,
    surtout baissier, le cas favorable. Le même modèle (A0) fait −17,5 % sur l'un et +14,7 % sur l'autre : **la performance
    dépend d'abord du régime de marché**, pas seulement de la méthode.
  - **Reproductibilité** : ré-entraîné sur une autre machine, le modèle rendu fait −9,5 % sur le mois officiel (contre −17,5 % chez
    Léa) : même diagnostic, mais l'entraînement n'est pas identique au bit près d'une machine à l'autre ; l'écart reste dans la
    dispersion entre seeds mesurée en D15 (écart-type ≈ 9 points).
- **Limites** : un seul nouveau test de 2,5 mois, surtout baissier ; ces chiffres ne remplacent pas le résultat officiel et ne
  prouvent pas que l'agent battrait le marché en hausse. Une suite naturelle : un agent qui détecte le régime (tendance longue en
  entrée, ou un modèle par régime) plutôt qu'un seul agent entraîné sur un régime.
- **Où** : `src/data.py` (`load_dataset(test_start, test_end)`), `src/plan.py` (SA/SB/SC), `scripts/post_test_scenarios.py`,
  `eval/post_test/`, `results/figures/post_test_scenarios.png`.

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
