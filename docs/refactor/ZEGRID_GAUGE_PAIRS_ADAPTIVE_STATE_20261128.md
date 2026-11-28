# Optimisation admission jauge pairs — 2026-11-28

Mission ZM-GAUGE-PAIRS-ADAPTIVE-20261128 ; branche perf/gauge-pairs-adaptive-reservations ; baseline 5bf6ac9256b400eef65977a2ee591b58ab49f64a.

- [x] Autorisation Tristan : attaquer optimisation jauge, simple/adaptative machines.
- [x] Branche isolée créée ; aucun changement Windows/run courant.
- [x] Baseline Junior : test_zegrid_r16m1_gauge_footprint.py : 5 passed / 7.12s.
- [ ] Coco : implémentation ciblée, réservations par image réutilisant existant et admission cohérente PLAN/ACTIVE/RUN.
- [ ] Validation indépendante Junior : diff, parité, admission CPU/RAM, spawn et télémétrie.
- [ ] Revue Nono, correction si nécessaire, décision Junior.

Invariants : science/reprise inchangées, marges 15% et budget 90% conservés, baseline de tous processus et pics parent/référence couverts, swap 1/1 et restore inchangés. Pas de nouveau framework/GUI/dépendance. Si sécurité requiert refonte lourde : blocker explicite, pas de sous-budget optimiste.

Mandat durable : /home/tristan/.openclaw/workspace/.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.mission.md
Rapport attendu : /home/tristan/.openclaw/workspace/.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.coco.r0.md
Prochaine étape : callback Coco puis vérification Junior ; pas de polling. Aucun commit/push/publication autorisé dans cette mission.

## Reprise demandée par Tristan

Session Coco confirmée `killed`, `abortedLastRun=true` ; rapport r0 absent. Inspection recherche interrompue, aucun code modifié. Reprise même mission/même session sans reset ; nouveau rapport attendu `.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.coco.recovery1.md`. Callback exact source obligatoire, aucun polling ni changement Windows.

## Coco — implémentation recovery-1 (2026-11-28)

- [x] Inspection dépôt/état : branche `perf/gauge-pairs-adaptive-reservations`,
  HEAD `5bf6ac9256b400eef65977a2ee591b58ab49f64a` ; seul ce STATE non suivi
  préexistait. Aucun commit/push/publication.
- [x] Réservation PAR IMAGE : `gauge_pair_reservation_bytes` réutilise les pics
  source déjà gelés (`pairs_reproject/prepare/normalize/weight`), baseline
  processus UNE fois, sous-phases séquentielles jamais sommées. Aucun coefficient
  réduit, aucune marge ni budget modifié.
- [x] Pic partagé séquentiel : `gauge_reference_peak_bytes` couvre construction
  référence tuilée + normalisation canonique et pondération PLEIN CANVAS du
  parent (réutilise les mêmes coefficients). Il n'est jamais ajouté au somme en
  vol : le pic de phase est `max(référence, somme des k réservations)`.
- [x] PLAN ACTIVE uniquement (`gauge_pairs_adaptive_plan`) : k = plus grand
  nombre de tâches dont les k plus grosses réservations tiennent sous le MÊME
  plafond marginé CPU/RAM ; plafond CPU = règle R16 existante, jamais augmentée.
  BBoxes réutilisées depuis `ProjectedFootprints` (aucune projection WCS en plus).
  Modèle strict/inconnu/zero, géométrie manquante, budget insuffisant ou absence
  de gain -> chemin conservateur historique avec raison explicite (fail closed).
- [x] Propagation : `ExecutionBundle.gauge_pairs_plan` ; `_r55_active_facts`
  fixe Np=k et publie `gauge_sequential_peak_bytes` ; les essais de sélection ne
  font que DIMINUER k (somme des k plus grosses). Counts et pairs restent
  séquentiels (`max`, jamais somme). Gauge restauré : aucune réservation,
  résidence mesurée inchangée. Crédit swap : pool ramené à 1.
- [x] RUN : `compute_global_gauge(pairs_plan=...)` dispatche les pairs via
  `pmap_reserved` réutilisé tel quel, ordre des résultats et `_pair_worker` purs,
  initializer/nettoyage référence inchangés. Plan désactivé/périmé/mauvais ordre
  -> `pmap` historique au compte conservateur du plan.
- [x] Télémétrie bornée : `diagnostics["pairs_adaptive"]` = cap configuré,
  cap effectif, max en vol observé, réservations min/max, agrégat réservé,
  pic référence, budget, raison de repli. Aucun event/manifest par tâche.
  Ligne log adaptive distincte du `workers=` configuré.
- [x] Tests : `tests/test_zegrid_gauge_pairs_adaptive.py` 18 passed / 19.58 s
  (plan mixte vs pire image, uniforme sans gain, tiny/strict/zero/missing,
  propagation PLAN->ACTIVE->requête et shrink, restauré, counts max, détail,
  parité bit-à-bit runtime, repli, crédit 1, plan périmé, nettoyage, spawn).
  Baseline mission `test_zegrid_r16m1_gauge_footprint.py` : 5 passed / 2.76 s.
  Suites existantes : r19 7 passed ; r55 envelope + gauge admission 100 passed ;
  r55 observe 8 passed ; r55d2 57 passed (2 échecs préexistants HEAD vérifiés) ;
  swap wiring 33 passed (2 échecs préexistants du même contrat budget 0.8/0.9).
- [x] A/B synthétique court Linux (16 images hétérogènes, 4x512 + 12x128) :
  parité science bit-à-bit, legacy 3 workers médiane 1.801 s -> adaptive 4
  workers médiane 1.658 s, `max_concurrent=4` observé. Voir
  `docs/qualification/zm-gauge-pairs-adaptive-20261128/ab_results.json`.
- [ ] Vérification indépendante Junior ; revue Nono ; décision finale.
- Limites : aucun gain garanti ni promis ; petite RAM/mono-CPU et corpus uniforme
  restent au chemin conservateur ; aucune preuve Windows/M33/GPU ; le pic
  référence parent est une borne source, non une mesure RSS.

## Junior — contrôle recovery1 / revue Nono lancée

- [x] Callback Coco source/mission/rapport vérifiés, diff réel inspecté HEAD5bf6ac9.
- [x] Gate indépendant : 30 passed / 34.36s (nouveaux tests, r16m1, r19), diffcheck PASS.
- [x] Défauts reproduits : `_r55_active_facts(gauge_workers=1)` retourne 11 depuis le plan ; témoin A/B legacy fixé 3 alors que règle réelle donne 4 (budget1932735283 / footprint424053328), adaptatif4 : gain attribuable NON PROUVÉ.
- [x] Nono review-0 lancé asynchrone, read-only, rapport attendu `.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.nono.r0.md`.
- [ ] Adjudication Nono puis rework borné même session Coco ; pas ACCEPT à ce stade.

Risques transmis : cohérence shrink/PLAN-ACTIVE-RUN, binding plan/canvas/science/switches, baseline processus inactifs et mémoire retenue, référence parent et crédit swap, diagnostics après shrink. Windows/run intact, aucun commit/push.

## Junior — revue Nono r0 / REWORK-1

Nono FINDINGS, source/mission/path conformes. Junior confirme les deux premières reproductions et exécute indépendamment : plan liste non vide -> AttributeError ; plan bounded valide passé avec bounded_pairs=False -> accepté adaptive=true cap3 (incompatible).

REWORK-1 envoyé même session Coco sans reset : plafonds explicites/shrink et diagnostics effectifs ; binding runtime géométrie/science/switches/budget et repli réellement sûr ; malformed failclosed ; A/B baseline réellement dérivée et retrait de la revendication1.09x ; test crédit1/1 avec couverture référence. Hypothèses shared/allocator non promues en défaut sans preuve ; justification statique top-k requise, pas de refonte lourde.

Rapport attendu `.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.coco.r1.md`. Mission non acceptée ; pas de commit/push/Windows/run modifié. Attendre callback sans polling.

## Coco — rework-1 après revue Nono r0 (2026-11-28)

- [x] **GA-B corrigé** : `_r55_active_facts` traite désormais un
  `gauge_workers` explicite comme un PLAFOND (`min(override, plan k, bundle
  sélectionné)`). Un bundle déjà réduit n'est jamais regrandi par une
  réobservation/reconstruction sans override. Le crédit swap force 1/1 PUIS
  recalcule `gauge_phase_bytes`/`gauge_sequential_peak_bytes` pour le singleton
  réel (référence incluse), donc la télémétrie ne publie plus un pic pré-shrink.
- [x] **Binding runtime** : le plan porte une identité déterministe
  canvas (id/taille/WCS), digest du modèle gelé, et digest par frame
  (FrameId + shape + bbox projetée + WCS). Le runtime recalcule cette identité
  sur SES frames/bboxes/modèle résolus et refuse tout mismatch. Les plans
  non-dict/non-int/bool/NaN/0/négatif/partiels sont refusés sans exception.
  Le fallback dangereux vers `_initial_bundle.gauge_pairs_plan` est supprimé.
  Identité non prouvée => chemin historique SÉRIEL (1 worker), pas un compte
  conservateur emprunté à un plan périmé. Identité prouvée et plan désactivé =>
  compte conservateur du plan, plafonné par le pool configuré.
- [x] **Crédit swap** : le `p_gauge_raw` présenté au crédit est
  `max(Fp historique, pic référence, plus grosse réservation)` pour un plan
  adaptatif ; l'enveloppe facturée du singleton est la même valeur. Le dispatch
  adaptatif est désactivé à cap 1 (crédit/pin/shrink) et le chemin historique
  singleton s'exécute. Restauré/legacy/observe inchangés.
- [x] **GA-A retiré** : l'ancien 1,09× était un artefact (3 codé en dur vs 4
  déjà admis par la politique). Nouvel A/B honnête
  `docs/qualification/zm-gauge-pairs-adaptive-20261128/ab_results_r1.json`
  (3 répétitions, médiane = échantillon central) :
  - corpus original : legacy réel = 4, plan `no_gain_vs_conservative` =>
    **NO_GAIN** attendu ;
  - sonde outlier (1×1024 + 15×128) : politique réelle legacy = 2, plan
    adaptatif = 4, `max_concurrent=4` observé, parité science exacte ; médianes
    4,151 s (legacy) vs 4,181 s (adaptatif) => **aucun gain de vitesse revendiqué**
    sur ce corpus synthétique minuscule.
  L'ancien `ab_results.json` reste intact pour audit.
- [x] **Borne mémoire (justification, pas de refonte)** : chaque réservation
  inclut UNE baseline processus ; la somme des k plus grosses couvre donc les k
  workers effectivement spawnés. Le pic est
  `max(pic référence séquentiel, somme en vol)` ; le dispatcher vérifie en plus
  chaque admission contre le budget restant. La borne ne prétend PAS qu'une
  tâche terminée libère son RSS : elle borne le pire ensemble simultané de
  tâches dispatchées, y compris les workers inactifs tant qu'ils existent.
  Le pic référence parent est facturé séparément une fois (pas de somme avec
  les pairs). Nono n'a pas trouvé de défaut mémoire concret ; aucune hypothèse
  n'est transformée en réarchitecture.
- [x] Tests rework : `tests/test_zegrid_gauge_pairs_adaptive.py` **26 passed**
  (33,40 s) ; baseline `r16m1` + `r19` **12 passed** (20,14 s) ; `git diff
  --check` PASS. Couverture ajoutée : override explicite, non-regrandissement
  d'un bundle réduit, crédit singleton + `p_gauge_raw`, identité science/strict,
  plan liste malformée, bool/NaN/0/négatif/partiel, frame order, shape/WCS
  changés, cap 1.
- Limites inchangées : aucun gain garanti, aucun Windows/M33/GPU, pas de
  mesure RSS, petit RAM/corpus uniforme restent conservateurs.

## Junior — rework1 vérifié / Nono review1 lancé

Callback Coco r1 conforme, HEAD5bf6ac9/statut/diff inspectés, diffcheck PASS. Gate indépendant : 138 passed / 40.00s (26 nouveaux, footprint, r19, envelope, admission).

Corrections principales présentes : plafond explicite/précédemment sélectionné, binding runtime, retrait emprunt initialbundle, plan liste repli, coût crédit singleton, A/B_r1 baseline réelle. Témoin original NO_GAIN4 ; outlier2->4 concurrence mais pas de gain temps (4.151/4.181s).

Junior reproduit deux trous restant : validateur accepte référence100 > budget10 avec peak100 ; frame_ids=7 lève TypeError malgré promesse total. Nono review1 asynchrone lancée pour confirmer/combiner prochains correctifs et vérifier coûts transportés, repli singleton/currentbudget, crédit et diagnostics. Rapport attendu `.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.nono.r1.md`. Pas ACCEPT ; aucune publication/Windows modifié.

## Junior — revue1 / REWORK-2 validation uniquement

Nono r1 FINDINGS confirme GV1 budget référence et GV2 frame_ids non total. Junior reproduit GV3 sur vrai plan R19n4 : référence356964076, réservation min356928804 ; identité correcte et coûts/référence abaissés à1 avec agrégat/peak3 -> accepté. Rework2 lancé même Coco sans reset : contrôle référence/peak<=budget, validation totale structurée des deux listes ids, comparaison des coûts/référence aux dérivations du modèle runtime existant ; tests purs + réel glue, pas de refonte ni nouveau benchmark.

Note revue Nono cap1 inexacte : source _cap<=1 refuse enabled puis chemin pmap historique ; rapport Coco correct sur ce point. Aucun défaut cap1 confirmé, ne pas changer ce code pour suivre la note erronée.

Rapport attendu `.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.coco.r2.md`. Toujours NON ACCEPT ; Windows/run/publication intacts. Attendre callback sans polling.

## Coco — rework-2 après revue Nono r1 (2026-11-28)

Corrections limitées au validateur de transport runtime, aux tests et à la doc ;
aucun changement science/coefficient/marge/architecture.

- [x] **GV-1** : `_validate_runtime_pairs_plan` vérifie désormais
  `reference_peak_bytes <= budget` ET `peak_bytes <= budget` (pas seulement le
  top-k). `(reference=100, budget=10, peak=100)` -> `plan_reference_over_budget`.
- [x] **GV-2** : `frame_ids` runtime ET `plan["frame_ids"]` doivent être des
  `list`/`tuple` de `str`, sinon `plan_frame_ids_invalid` sans exception
  (scalaire/dict/string/None refusés). L'égalité d'identité `None == None` est
  explicitement refusée (`plan_identity_unavailable`).
- [x] **GV-3** : le runtime re-dérive le plan COMPLET depuis le modèle courant,
  les frames ordonnées et les bbox DÉJÀ calculées via le helper pur
  `gauge_pairs_adaptive_plan` (aucune projection WCS/I/O/layout), puis compare
  exactement workers, réservations, référence, pic, budget et agrégat. Des coûts
  sous-estimés avec une identité correcte sont refusés
  (`plan_rederivation_mismatch`).
- [x] **Budget de confiance** : `compute_global_gauge` reçoit
  `pairs_budget_bytes` = plafond marginé de l'enveloppe ACTUELLE du bundle
  sélectionné (et non un champ mémorisé du build). Un plan sans budget de
  confiance est refusé (`plan_budget_untrusted`) ; un budget divergent est refusé
  (`plan_budget_mismatch` / `plan_rederivation_*`). Aucune croissance de budget
  ou de workers sur mismatch.
- [x] **Fallback** : un plan DÉSACTIVÉ (no-gain historique) peut utiliser son
  compte conservateur, plafonné par le pool admis du bundle. Tout plan ACTIVÉ
  qui échoue identité/arithmétique/provenance/budget ne réutilise PAS son
  « conservative_workers » : chemin historique SÉRIEL 1 worker. Aucun dispatch
  réservé n'est exécuté pour une preuve refusée (`max_concurrent` absent = 0).
- [x] **Note Nono §4 (cap 1)** : le code est correct et inchangé. `_cap <= 1`
  positionne `runtime_cap_one_conservative`, n'active PAS le dispatcher
  réservé et exécute le chemin historique singleton. Seule la formulation du
  rapport r1 « historical singleton path runs » correspond bien à ce comportement
  après repli ; aucune correction de code n'était nécessaire.
- [x] **Tests** : `tests/test_zegrid_gauge_pairs_adaptive.py` **30 passed**
  (31,35 s), dont GV-1, les DEUX slots GV-2, GV-3 réel (identité valide, coûts
  positifs sous-estimés), budget de confiance absent/divergent, et régression
  no-gain/identité/strict/credit/restauré/shrink/spawn conservée.
  Gates combinés : `r16m1` + `r19` + `r55_envelope` + `gauge_admission`
  **112 passed** (24,14 s) ; `git diff --check` PASS.
- [x] **A/B r1 regénéré** avec le budget de confiance (même politique réelle,
  même artefact `ab_results_r1.json`) : corpus original legacy=4, plan
  `no_gain_vs_conservative`, médiane 1,791 s, parité exacte ; outlier legacy=2,
  adaptatif=4, `max_concurrent=4`, médianes 3,459 s vs 3,416 s, parité exacte
  => **aucun gain revendiqué**. L'ancien `ab_results.json` reste pour audit.
- Limites : identité stricte (un WCS textuellement différent perd l'option, pas
  la sûreté) ; borne mémoire statique inchangée ; aucun Windows/M33/GPU.

## Junior — rework2 vérifié / Nono review2 lancé

Callback Coco r2 conforme, HEAD5bf6ac9/diff réel/statut inspectés, diffcheck PASS. Gate indépendant réellement exécuté : **142 passed / 47.53s**, 60 warnings (30 nouveaux + footprint/r19/envelope/admission).

Source vérifiée : référence/peak<=budget, deux listes ids typées, identité indisponible refusée, coûts/référence re-dérivés depuis modèle/bboxes courant, budget admis actuel passé par bundle sélectionné, preuve enabled invalide -> pas de reserveddispatch. Les tests GV reproduisent et ferment les trois erreurs ; parité et spawn inclus. A/B mis à jour budget : original NO_GAIN4 ; outlier2->4 sans revendication gain temps.

Nono review2 lancé, rapport attendu `.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.nono.r2.md` ; contrôle final borné GV1/GV2/GV3/budgetglue et correction de sa note cap1. Pas de nouvelle publication/commit/Windows/run changé. Attendre callback, puis décision Junior finale.

## Junior — clôture finale autoritaire

**ACCEPT LOCAL IMPLEMENTATION**, mission close après deux corrections et revue Nono r2 ACCEPT. GV1/GV2/GV3 clos ; contrôle indépendant final142 passed/47.53s60warnings, diffcheck PASS, branche/HEAD/statut connus. La mention gate encore en cours dans Nono r2 est supersédée par ce résultat réellement terminé. Aucune nouvelle exécution de tests nécessaire sans changement source.

Mécanisme adaptatif accepté, **gain de débit NON QUALIFIÉ** : original NO_GAIN4 ; outlier concurrence2->4 mais pas de gain statistiquement défendable. Aucun11->14 promis sur IC63, aucune qualification Windows/GPU, aucun fullfast vert revendiqué.

- [x] Implémentation, vérification Junior et revue Nono achevées.
- [x] Science/parité/spawn/admission/credit/restored et validation transport couverts par gates ciblées.
- [x] État local conservé sans commit/push/version/install/config/Windows/run modifié.
- [ ] Publication et qualification physique distinctes, non réalisées.

Rapport d'acceptation : `/home/tristan/.openclaw/workspace/.a2a-reports/ZM-GAUGE-PAIRS-ADAPTIVE-20261128.junior.acceptance.md`.
Prochain pas éventuel : intégration/publication autorisée puis essai isolé ; ne pas changer le run Windows en cours. Aucun worker encore attendu, pas de polling.

## Intégration beta autorisée — 2026-11-28

Tristan a ensuite autorisé la publication de la jauge avec le chevauchement compatible reprise et le correctif de finalisation. Le patch jauge accepté est inchangé et intégré à la mission ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128, Nono review2 ACCEPT, gates intégrés Junior51PASS puis8PASS. Les anciens statuts « non publié » concernent la clôture locale initiale ; reçu distant final dans `.a2a-reports/ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128.publication.json`.
