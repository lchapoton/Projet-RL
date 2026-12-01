# Analyse post-test : choix sur la validation, AVANT le nouveau test

Validation = 6 mois glissants finissant le 17/09/2026 (fold 1 = mois du test officiel, +21,1 %),
5 seeds, 30 runs par scénario (`compare_experiments("SA", ["SB", "SC"])`).

| Scénario | moyenne | delta vs A | t | bat B&H | runs perdants | Sharpe | drawdown | trades |
|---|---|---|---|---|---|---|---|---|
| A : 1 an de train | +0,1 % | | | 67 % | 40 % | 0,09 | 10,9 % | 58 |
| B : 2 ans de train | −1,9 % | −2,0 | −1,1 | 50 % | 53 % | −0,59 | 11,3 % | 79 |
| C : 2 ans + long only | −1,5 % | −1,6 | −0,9 | 50 % | 50 % | −0,21 | 8,3 % | 53 |

Par mois (rendement moyen, %) :

| fold | A | B | C | marché |
|---|---|---|---|---|
| 1 (17/08, test officiel) | −16,0 | −9,7 | +0,5 | +21,1 |
| 2 (17/07) | +1,7 | 0,0 | −0,3 | −1,5 |
| 3 (17/06) | +5,4 | +3,6 | −2,9 | −2,8 |
| 4 (17/05) | −4,1 | −5,7 | −12,6 | −15,7 |
| 5 (17/04) | +1,3 | +1,5 | +1,8 | +4,3 |
| 6 (17/03) | +12,4 | −1,0 | +4,5 | −0,2 |

**Choix selon la règle du projet (D12)** : aucun changement ne bat A (t < 0) → **A**.
Les trois scénarios (et le modèle rendu, A0) sont tout de même évalués et TOUS rapportés.
