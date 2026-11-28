# IC63 reprise avec anticipation CPU/GPU — 2026-11-28 (rework-1)

Mission ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128 ; branche
`feat/ic63-resume-cpu-gpu-overlap` HEAD `5bf6ac9256b400eef65977a2ee591b58ab49f64a`
(aucun commit créé). Historique : `coco.r0.md` (implémentation), `coco.r1.md`
(correctifs F1–F6 de la revue Nono r0).

## Autorisation

- [x] Tristan autorise la vérification de compatibilité, l'implémentation ciblée
      et la publication beta APRÈS validation Junior / revue Nono. Aucune
      publication par Coco.
- [x] Live Windows LECTURE SEULE : run_id
      `zegrid-2026-11-28T09-20-56-0100-single-1795863834255533100`,
      génération 49 stable, 48 commits (42 COMPLETE + 6 EMPTY_VALIDATED),
      254 objets SHA256 conformes, index invalid 0, `gauge.json` /
      `geometry.json` présents. Aucun fichier Windows, process ou config touché.
- [x] Contrats figés respectés : `dense`, GPU/per-Cell figé, ram_tile 499,
      tile 32. RAM/workers/prefetch restent des paramètres RUNTIME.
- [x] Schémas réels du store : `zegrid-run-resume-state-v1`,
      `zegrid-run-admission-contract-v1` (v2).

## Mécanisme (ciblé, pas de nouveau moteur)

Le crédit historique facturait le CACHE ENTIER (8 724 578 272 B pour la Cell
3362) comme RAM résidente pour CHAQUE slot en attente : à `p = 1` cela ajoutait
8,72 GB au pic de 13,52 GB → 22,2 GB > B_plan 18,45 GB → refus systématique.

Sous le provider DENSE, un payload EN ATTENTE ne retient que des métadonnées
(`_prepare_stack_cell` ferme son provider avant de retourner, le cache est
file-backed sur disque), et l'espace dense du consommateur n'existe que PENDANT
la consommation (`_consume_stack_cell` rouvre le provider). Le crédit est donc
scindé par propriétaire RÉEL :

| Propriétaire | Terme | Source |
| --- | --- | --- |
| slot en attente | `_r55_dense_staged_resident_bytes` | constante bornée + 1 KiB/frame |
| producteur | `concurrent_producer_bytes` | `ram_contract.cache_per_cell_bytes` |
| consommateur | `entry.admitted_host_bound(tile)` (par Cell) | même borne streaming PLAN |

- [x] `BoundedPipeline(consume_reserve_bytes=...)` : bail HOST du consommateur
      acquis juste AVANT `consume()` et libéré avec l'unité.
- [x] **REWORK-1 (F1)** : cette acquisition est une **tentative unique NON
      bloquante** (`BufferLedger.try_reserve`). Le consommateur détient encore
      son bail de staging, le pipeline est mono-consommateur : attendre ne
      pourrait jamais progresser. Échec ⇒ `PipelineCreditRefused`
      (sous-classe de `PipelineAccountingError`) avec
      `reason=consumer_credit_cannot_fit_while_staged:*`, ledger équilibré,
      threads joints, aucune double libération. Les attentes LÉGITIMES
      (transitoire producteur, réconcilié par son propre thread) gardent
      `reserve()`.
- [x] **REWORK-1 (F2)** : le crédit staged s'applique AUSSI à la résidence
      prefetch **par Cell** du plan per-Cell
      (`prefetch_resident_by_cell`). Sans cela, un `p = 1` de référence rendait
      le plan per-Cell insatisfiable pour les Cellules pending les plus
      profondes (le même défaut, par Cell).
- [x] Actif uniquement pour une jauge RESTAURÉE/IMPORTÉE vérifiée (jamais
      `bounded`). Un run **sans jauge restaurée ou importée** garde sa
      comptabilité historique à l'octet (F6 : un import vérifié est un cas
      légitime d'activation, pas seulement une reprise).
- [x] Profondeur plafonnée à UNE Cell en avance (`(0, 1)`) ; le `bounded` garde
      `(0..4)`.
- [x] Marges inchangées (PLAN 9/10, marge 15 %, VRAM 90 %), aucun dépassement
      d'identité/science/WCS/gauge/géométrie/halo.
- [x] Diagnostics additifs : `run.prefetch_credit`, `policy.credit_model`
      (schema `r57-dense-staged-consumer-credit-v1`, `staged_slot_cap`,
      `consumer_workspace_bytes`, `consumer_workspace_added_by_tile`,
      `producer_owner_bytes`), `pipeline.consume_credit`
      (dont `refusals` et `basis=admitted_cell_bound_model_bytes`) et
      `run.overlap`.

## Faits IC63 réels (rework-1)

- 3 399 frames ; canvas **hauteur 2 672 × largeur 2 726** (le rapport r0
  l'avait transposé) ; **19 colonnes × 11 lignes = 209 Cellules** de géométrie,
  dont **200 non vides** et **9 vides** ; halo 128 ; per-Cell tile 32.
- La Cellule la plus profonde **pending** est `r0004c0006/0007/0008` avec
  **n = 3399** (patch 499×400, 499×399, 499×400) ; `r0002c0007` (n = 3362,
  patch 499×399) est **COMPLETE** — ce n'était pas le pire cas à traiter.
- B_plan observé = 18 446 244 249 B (facteur d'enveloppe 9/10, net
  20 495 826 944 B).
- Termes recalculés par le code (aucune allocation, aucune table recopiée) :

| terme | valeur |
| --- | --- |
| consommateur ajouté (n 3399, 499×400, tile 32) | 13 329 607 680 B |
| producteur transitoire (11 workers) | 435 557 440 B |
| slot metadata (1 024 B/frame) | 3 808 256 B |
| baseline partagée | 356 515 840 B |
| pic de stack projeté | 14 125 489 216 B |
| + assemblage (halo 403 779 232 + cœur 116 541 952, 200 Cellules actives) | 520 321 184 B |
| agrégat brut | 14 645 810 400 B |
| ×1,15 (marge gelée) | 16 842 681 960 B ≤ 18 446 244 249 B |

Admis avec ~1,60 GB de marge. Le plan per-Cell reproduit exactement les
agrégats read-only de Junior : 13 686 123 520 B (patch 400), 13 658 942 464 B
(patch 399), 13 520 262 144 B (r2c7 n=3362).

Limites : preuve de modèle sur le net observé, pas une garantie sur la RAM
future ; le crédit consommateur est une **BORNE DE MODÈLE admise**, pas une RSS
mesurée ni une allocation réconciliée (asymétrie assumée avec le producteur,
qui réconcilie sa prédiction à la taille du payload — une taille d'OBJET, pas
une RSS physique). Aucun contrôleur RSS n'est ajouté sur hypothèse.

## Validation (rework-1)

- [x] `tests/test_zegrid_ic63_resume_overlap.py` : **19 tests** (faits IC63
      réels, contrôle « ancien crédit », plafond à 1, PLAN == APPLY == RUN,
      pression, hétérogénéité Cellules vides/pending + plan per-Cell,
      prédicat d'activation, ledger stagé/consommateur, **deux régressions de
      blocage F1** + crédits qui passent isolément mais pas conjointement +
      erreur consommateur après acquisition du bail + forme admise C+P+Q qui
      tourne, reprise RÉELLE ancien writer → nouveau reader en sous-processus,
      import isolé).
- [x] Reprise sous-processus : ancien writer = arbre du commit de base, arrêt
      APRÈS 3 commits durables (crash honnête), nouveau reader = ce worktree,
      reprise `auto`. Jauge/géométrie RESTAURÉES, seules les Cellules pending
      sont produites/consommées, commits conservés à l'octet, `finalized`
      false → true, `prefetch = 1` admis, recouvrement réel prouvé, ledger
      équilibré (`refusals = 0`), Cellules COMPLETE **et** EMPTY présentes,
      FITS identiques au run frais, budget de pression refusé sans invalider
      le store (copie).
- [x] Portes : `pytest -q tests/test_zegrid_ic63_resume_overlap.py` → 19 PASS ;
      `+ tests/test_zegrid_gauge_pairs_adaptive.py` (42 PASS au total)  ; les 2 e2e de finalisation
      → 2 PASS / 142 warnings ; `test_zegrid_r55e2_active_gpu_prefetch.py`
      (32) + `r56_bounded_prefetch_credit` + `r56_rework1_credit` → 67 PADSS,
      2 échecs `_LPBundle` **pré-existants** (reproduits sur l'arbre de base).
- [x] Aucune assertion affaiblie ; seuls le nouveau fichier de test et les
      fichiers déjà acceptés ont été touchés.

## Précisions de sémantique (rework-2)

- Un `PipelineCreditRefused` est une erreur du CONSOMMATEUR : `BoundedPipeline.run()`
  la relève AVANT le contrôle `ledger.balanced`. L'équilibre du ledger est donc
  une mesure INDÉPENDANTE (télémétrie / tests), jamais une garde qui précéderait
  l'erreur ; aucune erreur primaire n'est masquée.
- Un refus de crédit à l'exécution AVORTE la tentative : les commits durables
  déjà faits restent valides et une reprise reste possible. Ce n'est PAS un
  repli automatique `p = 0` : le `p = 0` sous pression est choisi à l'ADMISSION
  (plan), une étape différente.
- Le plan per-Cell publie 200 entrées NON VIDES (une par Cellule pourvue) pour
  209 Cellules de GÉOMÉTRIE ; les 9 vides n'ont pas d'entrée et ne produisent
  aucune unité.

## Reste à faire (hors Coco)

- [ ] Revue Junior/Nono du rework-1, puis intégration et publication beta
      autorisée (par Junior). GPU simulé : aucun débit CUDA revendiqué.
- Observation hors périmètre (pré-existante, NON corrigée) : la branche de
  refus per-Cell de `_r55_active_gpu_decide` référence
  `zgr.REASON_REFUSE_HOST_RAM`, absent de `gpu_readiness` (AttributeError si un
  plan per-Cell échoue). Présente à l'identique dans l'arbre de base ; le
  rework-1 fait en sorte que le plan per-Cell IC63 soit ADMIS, donc ce chemin
  n'est pas emprunté.

## Junior — rework1 vérifié / Nono review1

Callback Coco r1 conforme, source try_reserve/typedrefusal inspecté ; métadonnées de staging restent chargées (pas de faux transfert supprimant un buffer vivant). Reproduction EXACTE ancienhang95+10/budget100 : refus PipelineCreditRefused consumer_credit_cannot_fit_while_staged:would_wait_for_release, ledgerbalancedTrue/threadsjointsTrue.

Gate indépendante intégrée : **51 passed / 102.97s, 182 warnings** (19nouveaux reprise/credit/modèle réel +30jauge +2finalisations). Sourcegauge acceptée inchangée ; diffcheckPASS, état3sources+docs/tests attendus.

Reçus Coco conservés vérifiés indépendamment : new_receipt.json SHA41ed9a83f77812bac33ba5cb4b2c71acce85f9438085693f9a45082db134d41e ; old_receipt SHA655fbcd7d3208db7850c4ec1aa828528123c823e97d0ed15a5ba4243c74110ba. FITS reprise/fresh science9186c75591bb1dbf74bb484d72f4c203d9152c6a02cf4ce98312a3a711f39c9e, coverage6fcf69b95952014edf298748eaa05df63b66430b3860534faa34aa8a8268cc47 exacts. Source/report modèle3399/200actives/canvasH2672W2726 corrigé, agrégatmargé16842681960B<B18446244249B.

Nono review1 lancé, rapport attendu `.a2a-reports/ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128.nono.r1.md`. Audit F1/F2 et triage branche de refus zgr.REASON_REFUSE_HOST_RAM inexistante(préexistante). Publication autorisée mais attend décision finale ; aucune action Windows/run/install/config/push.

## Junior — Nono review1 / REWORK2 minimal refus per-Cell

Nono confirme F1..F6 fermés, parité/reprise/plafond1 et modèle3399 vérifiés. Unique blockerG1 : deux constantes host-RAM refus référencées dans le mauvais module zgr au lieu de renv, préexistant mais directement pertinent à la cible sous pression.

Junior reproduit via vraie décision percell et helperrefusValueError : AttributeError au lieu de _R55GpuRefused. REWORK2 même Coco sans reset, exactement2identifiants+1testnegativepath et précisiondoc. Le consommateur refuse runtime par arrêt explicite avec commits conservés, pas dégradation automatiquep0 ; admissionpeutchoisirp0 séparément. Erreur primaire prioritaire avant contrôle ledger, équilibre mesuréindépendamment.

Rapport attendu `.a2a-reports/ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128.coco.r2.md`. Publication autorisée toujours retenue jusqu'au dernier correctif vérifié. Aucun Windows/run/config/commit/push changé.

## Junior — rework2 / gate finale ciblée et publication en attente revue

G1 source vérifiée : exactement2références de raison host-RAM passent du module zgr inexistant à renv propriétaire. Nouveau test vraie décision percell refusValueError : type _R55GpuRefused/raisonfermée/chaînecause/no writes. Docm1/m2 corrigé, aucune autre sémantique.

Gate indépendante sur arbre final : **8 passed / 74.05s, 130 warnings** (G1, modèle3399, hétérogénéité,2reprosancienhang,oldwriter/newreader,2finalisations). Gate indépendante51PASS102.97s précédente couvrait déjà jauge30 inchangée et tous les19tests avant ajoutG1. Source photometric et testjauge hashes inchangés ; pas de prétention suite entière verte.

Fichiers source finaux : modeSHA4c9c2261f073509614b95bb14357d7e005cd9b00dcdb17da5a6058de0b5da249 ; parallelSHAddc805db61117035ca81276aeaad2f9202eb89faed0daa42f85766debd6e927d ; photometricSHA3679c835b22e066d548ff447b2a6afb8304056bea548c2abdea34267be3de745. Attendus8fichiers publication :3sources,2tests,3docs ; aucun autre fichier inattendu.

Nono review2 limitéG1 lancé, rapport attendu `.a2a-reports/ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128.nono.r2.md`. RemoteBeta toujours5bf6ac9. Autorisation Tristan commit+pushbeta après revue/gates acquise ; ne pas redemander. Aucune actionWindows/run/config/install ni push encore réalisé.

## Junior — ACCEPT final / préparation publication beta autorisée

Nono review2 **ACCEPT** lu et vérifié, G1 fermé par reconstruction SHA/14tests ciblés reviewer, F1–F6 clos. Gate finale Junior terminée **8PASS74.05s130warnings** sur arbre final, précédente51PASS102.97s182warnings pour jauge+reprise ; pas de suite complète verte revendiquée (fixtures legacy périmées documentées). Empreintes3sources+2tests identiques à l'arbre validé, statut8fichiers attendus, diffcheckPASS.

Décision **ACCEPT / READY_BETA**, publication explicitement autorisée par Tristan (« vérifies la compatibilité puis assures toi que une fois publié sur beta j'aurais effectivement une reprise de run avec chevauchement »). Intégration contient jauge adaptative+reprise dense staged/consumerp1+correctif finalisation GPU+refus typés. Le mode ne change ni contrats scientifiques ni cellules gelées, pas d'upgrade policy dense.

Reprise validée ancien writer5bf6ac9→nouveau reader processus distinct, cellules/jauge restaurées, outputs bit-identiques, overlap produit CPU réellement observé sous GPU simulé. Modèle réel IC63 max3399/200entrées/209géométrie/halo128/percell32 admissiblep1 : agrégat marge16842681960B<B18446244249B. Ce n'est pas une reprise déjà faite sur Windows ni une promesse de RAM future ou de gain de débit CUDA.

Procédure utilisateur après publication : arrêter normalement puis fermer l'ancienne instance ; mettre à jour beta ; relancer avec le MÊME dossier de sortie/entrées, repriseAuto, GPU et per-cell conservés. Les cellules validées sont réutilisées ; cellule interrompue peut être recalculée. Contrôler le reçu prefetch_credit : staging_class=dense_staged_metadata_resume, effective_prefetch_units=1, status=admitted. Budget insuffisant : admissionpeutchoisirp0 ; garde runtime peut arrêter proprement l'essai en conservant les commits. Pas de forçage hors budget.

Aucun Windows/run/config/dataset/install modifié par Junior/Coco/Nono. Commit+pushfastforward beta à effectuer par Junior ; reçu SHA/remote durable hors dépôt `.a2a-reports/ZM-IC63-RESUME-CPU-GPU-OVERLAP-20261128.publication.json`. Les notes antérieures « non publié » sont historiques, supersédées uniquement par ce reçu distant vérifié.
