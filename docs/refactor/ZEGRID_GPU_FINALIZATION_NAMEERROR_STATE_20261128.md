# Correctif local finalisation ACTIVE GPU — 2026-11-28

Mission ZM-ACTIVE-GPU-FINALIZATION-NAMEERROR-20261128 ; branche `fix/active-gpu-finalization-nameerror`
HEAD `5bf6ac9256b400eef65977a2ee591b58ab49f64a` (base inchangée, aucun commit créé).

## Fait

- [x] Comparatif précédent clos : mécanisme accepté, débit INCONCLUSIVE, pas de publication.
- [x] Baseline Junior 1 FAIL / 30.01 s / 67 warnings, `NameError: name 'bundle' is not defined`
      à `zemosaic_zegrid_mode.py:26496`, après empilement/commits GPU et AVANT publication.
- [x] Cause : le bloc `policy.shrink_order` du chemin ACTIVE GPU lisait un nom `bundle`
      inexistant. La fonction `_run_r55_active_gpu_units` ne reçoit que `gpu_bundle`
      (signature : `gpu_bundle, gpu_mapping, gpu_decision, gpu_candidate, unit_progress,
      result_registry, pending_cell_ids`) ; aucune variable locale `bundle` n'est liée.
- [x] Correctif = **une seule expression** : `getattr(bundle, "stack_working_set", "")`
      → `getattr(gpu_bundle, "stack_working_set", "")` (ligne 26496).
      `gpu_bundle` est le bundle admis de CETTE fonction ; `effective_bundle` en dérive via
      `_r55_active_gpu_apply` qui recopie `stack_working_set` (`mode.py:15546-15553`), donc la
      classe de working set lue est la même. Aucun try/except, aucun shim global.
- [x] Audit lexical borné (AST, `ast.walk` de la fonction + ses 22 fermetures imbriquées) :
      exactement **1** `Name` chargé `bundle` dans toute la fonction (ligne 26496), 0 dans les
      fermetures, `bundle` jamais lié localement. Les autres occurrences sont des arguments
      nommés (`bundle=_gpu_current_bundle()`, `bundle=bundle_new`) ou des variables liées
      (`bundle_new`), non concernées.
- [x] Invariants : le rung `column_batch` n'est ajouté que si le bundle fourni est réellement
      `WORKING_SET_EXTERNAL` ; sinon le bloc policy reste identique à l'octet. Aucun changement
      backend/maths/tuiles/compteurs CPU/graphe/config/récupération/identité.

## Validation observée (local, `PYTHONPATH=src`)

| Test | AVANT (HEAD, stash du correctif) | APRÈS |
| --- | --- | --- |
| `tests/test_zegrid_r55e2_active_gpu_prefetch.py::test_simulated_active_gpu_executes_pipeline_and_publishes_exact_output` | 1 failed — `NameError ... :26496` (22.53 s) | **1 passed** (25.02 s, 38 warnings) |
| `tests/test_zegrid_gpu_percell_tiles.py::test_off_and_on_publish_bit_identical_science_cpu_partition` | 1 failed — `NameError ... :26496` (5.11 s) | **1 passed** (7.85 s, 50 warnings) |

- `zz.bundle` absent avant ET après chaque exécution (vérifié dans le même process que pytest) :
  aucun shim de qualification n'est impliqué.
- Voisins bornés : `test_zegrid_gpu_percell_tiles.py::test_q3_off_payloads_omit_percell_tiles`
  + `tests/test_zegrid_m33_p1_batch_shrink.py` (fichier entier) → **23 passed** (3.80 s).
- Les deux tests d'acceptation portent leurs propres témoins : parité FITS octet-à-octet
  (`_digest(out/name) == _digest(legacy_run/name)` pour tous les `FITS_NAMES`), ledger de
  prefetch équilibré, threads joints, cellules durables publiées, et science ON/OFF identique.

## Non couvert / limites

- Aucun test ACTIVE GPU existant n'exerce la classe `WORKING_SET_EXTERNAL` (grep : 0 occurrence
  dans les deux fichiers) : le rung `column_batch` reste prouvé par lecture de code, non par test.
- Pas de GPU physique : GPU simulé (conso CPU sous config GPU) comme dans les témoins existants.
- Échecs de baseline hors périmètre (fixtures périmées .8/.9, `_LPBundle`
  `unexpected_gpu_parity_qualified`) non traités, aucune assertion/porte de test modifiée.

## État git

- `M src/zemosaic/zemosaic_zegrid_mode.py` (1 insertion / 1 suppression), blob `adfb021ca1f0e5f5b8c58313ed878ae1c2ffe511`.
- `?? docs/refactor/ZEGRID_GPU_FINALIZATION_NAMEERROR_STATE_20261128.md` (ce fichier).
- Aucun commit/push/merge/tag/version/release/deploy ; aucun autre worktree touché ; run Windows
  en cours inchangé (ancien code, non corrigé par ce patch).

## Étape suivante

Revue ciblée indépendante (lexicale + un des deux tests d'acceptation) sur ce patch local, puis
décision de Junior sur la publication bêta. Ne pas présenter ce correctif comme appliqué au run
Windows en cours ni comme une garantie de finalisation.

## Junior — vérification indépendante / Nono review0

Callback Coco source/mission/path vérifiés, diff réel exactement1expression, HEAD5bf6ac9/statut/diffcheck connus. AST après patch zéro Name chargé bundle dans fonction et closures. Gate Junior combinée : **2 passed / 33.20s, 142 warnings**, les deux tests existants de finalisation, import worktree explicite, zz.bundle absent AVANT et APRÈS dans le même process. GPU simulé seulement.

Artefacts Coco conservés relus indépendamment : FITS science b8f1cbc6... et coverage365dbf06... identiques aux témoins legacy ; manifest GPUstatus executed. Aucun changement science/performance/reprise/policyCPU demandé.

Nono revue ciblée lancé, rapport attendu `.a2a-reports/ZM-ACTIVE-GPU-FINALIZATION-NAMEERROR-20261128.nono.r0.md`. Pas encore ACCEPT final ; Windows/run/beta inchangés, aucun commit/push. Attendre callback sans polling.

## Junior — clôture locale finale

**ACCEPT LOCAL FIX** après Nono review0 ACCEPT, gate indépendante2PASS33.20s142warnings sans zz.bundle global, AST0bareloads, sorties FITS témoins exactes. Diff final1expression ; blobadfb021ca1f0e5f5b8c58313ed878ae1c2ffe511 ; SHA4001f3ef153f7878a2c4c5268d25bae451a941e09a59590043bb05dd2d499cd0 ; aucun changement après gate donc pas de répétition.

Précision revue : apply force external quand external_class, sinon copie classe ; la route external exclut actuellement ce helper GPU, donc aucune correction supplémentaire ni test miroir requis. Pas de qualification native/performance.

Beta distant toujours5bf6ac9 vérifié ; aucun commit/publication/config/install/Windows/run/dataset touché. Ce correctif ne change pas le processus Windows déjà lancé. Comparatif précédent clos comme preuve mécanisme seulement, gain réel encore INCONCLUSIVE. Rapport final `.a2a-reports/ZM-ACTIVE-GPU-FINALIZATION-NAMEERROR-20261128.junior.acceptance.md`. Aucun worker encore attendu.

## Intégration beta autorisée — 2026-11-28

Correctif accepté inchangé intégré avec la jauge et le chevauchement de reprise à ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128. Publication autorisée par Tristan ; revue finale ACCEPT, les deux tests de finalisation repassés dans la gate finale8PASS74.05s. Pas d'application à chaud au processus Windows. Reçu distant final dans `.a2a-reports/ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128.publication.json`.
