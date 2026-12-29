# ZeMosaic 5.5.0 beta — Activation PowerShell temporaire de la stratégie photométrique ZeGrid

**Référence :** `ZM-550-PS-FLAG` · 29/12/2026 · branche `beta`
**Portée :** activer, sans GUI ni nouvelle option persistante, la stratégie photométrique ZeGrid (`legacy` / `global_graph` / `hybrid_two_pass`) pour toutes les exécutions ZeGrid lancées depuis cette instance de ZeAlfie, via une variable d'environnement de session PowerShell.

---

## Ce que fait la variable

- Nom exact : **`ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY`**.
- Elle est lue **à chaque appel** d'une exécution ZeGrid, jamais au chargement du module : une valeur absente, vide ou composée uniquement d'espaces laisse la configuration persistée inchangée.
- Une valeur non vide est normalisée et validée exactement comme la clé de configuration `zegrid_photometric_strategy` (casse et espaces ignorés) : `legacy`, `global_graph`, `hybrid_two_pass`.
- Une valeur invalide est **refusée explicitement** (`ValueError` nommant la variable et les valeurs acceptées) : aucun repli silencieux. Une configuration ZeMosaic invalide reste refusée en premier : la variable ne masque jamais une mauvaise configuration.
- La variable **n'est jamais écrite** dans la configuration, ni dans `setx`, ni dans l'environnement partagé. Modifier la variable ou fermer PowerShell ne change pas la valeur déjà héritée par une instance ouverte. Fermer ZeMosaic puis ZeAlfie et les relancer depuis le terminal voulu pour appliquer un changement.
- La **source** (variable ou clé de configuration) ne fait pas partie de l'identité d'exécution : à jeton effectif égal, le plan est le même et les contrôles de compatibilité de reprise s'appliquent au **choix effectif**. `legacy` par défaut, chemin historique intact (aucun changement algorithmique ni d'identité).

---

## Prérequis

1. **Mise à jour de ZeMosaic 5.5.0 beta via ZeAlfie** — choisir le canal **beta** et vérifier la version **5.5.0** avant le test. L'activation par variable ne crée ni widget ni réglage persistant.
2. **Fermer entièrement ZeAlfie et ZeMosaic** avant de relancer depuis le même terminal PowerShell, afin que la variable soit héritée par la nouvelle instance.
3. Chemin par défaut de ZeAlfie (per-user, sans admin), vérifié dans `docs/windows-installer.md` de ZeAlfie :
   `%LOCALAPPDATA%\Programs\ZeAlfie\appenv\Scripts\zealfie-gui.exe`.
   Adapter le chemin si l'installation est personnalisée.

---

## Procédure PowerShell (session temporaire)

Ouvrir un PowerShell **utilisateur** (pas administrateur), après avoir fermé ZeAlfie et ZeMosaic :

```powershell
# 1) Stratégie à tester pour CETTE session uniquement (exemple : D2 bis)
$env:ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY = 'hybrid_two_pass'

# 2) Lancer ZeAlfie depuis ce même PowerShell (chemin par défaut)
& "$env:LOCALAPPDATA\Programs\ZeAlfie\appenv\Scripts\zealfie-gui.exe"
```

Dans cette instance ZeAlfie :

1. Ouvrir **ZeMosaic**.
2. Activer explicitement **ZeGrid**.
3. Mode de gauge : **Auto** ou **Global** (jamais **Per-cell** : la stratégie photométrique impose `global` et refuse `per_cell`).
4. Normalisation **`sky_mean`** et pondération **`noise_variance`** (exigences de la Passe 1/Passe 2).

### Essais recommandés (un dossier de sortie distinct par stratégie)

Depuis la même session PowerShell, relancer l'essai avec chaque valeur :

| Essai | Valeur de la variable | Attendu |
| --- | --- | --- |
| Témoin D2 | `$env:ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY = 'global_graph'` | Plan Passe 1 `global_graph`, manifeste avec bloc `photometric_plan`, sortie distincte |
| Candidat D2 bis | `$env:ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY = 'hybrid_two_pass'` | Plan Passe 1 `hybrid_two_pass`, manifeste avec bloc `photometric_plan`, sortie distincte |
| Legacy forcé | `$env:ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY = 'legacy'` | Chemin historique, override tracé dans le log, **aucun** artefact `photometric_plan.json` |
| Retour normal | `Remove-Item Env:ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY -ErrorAction SilentlyContinue` | Plus aucune ligne d'override dans le log ; retour à la configuration normale (`legacy` par défaut) |

Entre deux essais : fermer ZeAlfie/ZeMosaic, changer la valeur de la variable dans le même PowerShell, relancer ZeAlfie par la commande ci-dessus, puis ouvrir ZeMosaic depuis cette instance. Utiliser à chaque fois un **dossier de sortie distinct** pour ne pas mélanger les manifestes et sorties.

> **Ne jamais** utiliser `setx`, ni modifier les variables d'environnement système/utilisateur partagées. La variable doit rester strictement locale au processus PowerShell courant.

---

## Vérifications attendues

- **Journal (log) de l'exécution** : lorsqu'une valeur non vide est fournie, une ligne explicite nomme la variable `ZEMOSAIC_ZEGRID_PHOTOMETRIC_STRATEGY` et le jeton effectif (y compris `legacy`). Aucune ligne supplémentaire si la variable est absente ou vide.
- **Manifeste** (`zegrid_manifest.json`) :
  - `global_graph` / `hybrid_two_pass` : présence du bloc `photometric_plan` (`strategy`, `origin: computed`, `plan_sha256`, `pass1_duration_s`), gauge `global` ;
  - `legacy` : pas de bloc `photometric_plan`, pas de `photometric_plan.json`.
- **Sortie distincte par stratégie** : chaque essai écrit dans son propre dossier ; science/couverture ne sont comparées qu'entre exécutions réellement équivalentes (même jeton effectif, même configuration).
- **Parité** : un essai piloté par la variable et le même essai piloté par la seule clé de configuration doivent produire le même `plan_sha256` et des pixels science/couverture identiques (vérifié par les tests automatisés ci-dessous).

---

## Validation automatisée (dépôt, sans Windows ni ZeAlfie)

```bash
.venv/bin/python -m pytest -q tests/core/test_core_zegrid_photometric_*.py --tb=short --show-capture=no
git diff --check
```

Tests neufs (`tests/core/test_core_zegrid_photometric_env.py`) :

- `test_env_precedence_and_no_leak` — absent / vide / espaces, normalisation casse/espaces, conflits variable vs configuration, retour immédiat après suppression dans le même processus ;
- `test_invalid_strategy_env_refused` — refus explicite d'une valeur invalide avant tout travail, configuration invalide jamais masquée ;
- `test_env_subprocess_matches_config` — vrais processus Python enfants (environnement hérité type ZeAlfie), deux stratégies, parité `plan_sha256`/science/couverture vs essai par clé seule, `legacy` forcé sans effet persistant.

---

## Limites expérimentales

- **Coût et volume de la Passe 1** : la construction du plan photométrique ajoute un temps et un volume disque dédiés, non chiffrés sur données réelles dans cette fiche.
- **RAM** : la Passe 1 est bornée en mémoire, mais son pic réel sur de gros jeux n'est pas qualifié ici.
- **Qualification incomplète** : le banc **M106 complet** (limite temps 1200 s) et **Windows** ne sont **pas qualifiés** par cette fiche ; le témoin réduit ci-dessous ne les remplace pas.
- **M45** : aucune promesse ni qualification M45 ; les graines réservées ne sont pas touchées.
- Les valeurs `global_graph` / `hybrid_two_pass` restent expérimentales et opt-in ; `legacy` demeure le défaut.

### Interprétation des poids

La première passe attribue à chaque brute un poids global à partir des recouvrements entre poses. La seconde passe réutilise ce poids dans chaque cellule, sans le réestimer. La part effective de chaque brute varie par pixel selon les autres poses présentes, les masques, la pondération des bords et les rejets.

Sur un essai CPU limité à huit poses de M106, les trois modes ont fourni la même couverture. Sur 29 étoiles d'une zone couverte par deux poses, le flux médian relatif à la 5.4.0, mesuré dans un rayon de cinq pixels après soustraction du fond local, a baissé d'environ 12 % avec D2 et D2 bis. La différence de poids suffit à reproduire cet écart local. Ce résultat ne permet pas de classer les trois stratégies. Pour comparer, garder les mêmes entrées et réglages et choisir un dossier neuf par essai.
