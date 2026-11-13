# Literature and source log

Access date for every entry: **2026-11-13**. Metadata (title, authors, dates, comment, journal reference, DOI) was pulled from the arXiv API (`export.arxiv.org/api/query`) unless stated; full text was read only where marked "full text read". Status column: **PR** = peer-reviewed venue confirmed by a primary source, **PR-claimed** = acceptance stated only in the arXiv comment or author page, **Preprint** = no venue found.

Search log (queries and outcome) is at the bottom. This is a focused screen, not a systematic review.

## A. Works cited in the proposal / literature review

| Key | Full citation | Stable ID | Status | Claim it supports here | Check result / limitation |
|---|---|---|---|---|---|
| GLAD | Chen, S.-F., Peng, K.-C., Wu, J.-C., Cheng, W.-H., Hua, K.-L. "See More, Detect Less? Taming Information Leakage in Multi-View Anomaly Detection." v1 2026-08-25. | arXiv:2608.25168; DOI 10.1145/3767308.3835123 | PR-claimed: arXiv HTML header carries the ACM MM '26 proceedings block (Rio de Janeiro, 10-14 Nov 2026) and DOI. ACM DL page not opened. | Cross-view information leakage in multi-view AD is already named and addressed. | **Full text read (arXiv HTML).** Their leakage = *normal cues from intact views* letting the decoder reconstruct anomalous regions. They restrict fusion (token replacement, gating). Experiments: Real-IAD, MANTA-Tiny, ablations, a missing-view test (views masked out). **No experiment that holds a target fixed and swaps a clean source for a defective one was found.** Proposal cites it as arXiv only; the reference should add the ACM MM venue once verified on ACM DL. |
| GeoMAD | Chen, S.-F., Wu, J.-C., Peng, K.-C., Cheng, W.-H., Hua, K.-L. "GeoMAD: Geometry-Aware Multi-View Anomaly Detection via Deformable Fusion and Distributional Alignment." v1 2026-08-27. | arXiv:2608.26724 | Preprint | Cross-view correspondence is an active topic; alignment is not contamination control. | Abstract + metadata only. |
| PADFormer | Wang, R., Qian, Y., Yu, F., Lu, Y., Wang, D., Zhang, H., Huang, J. "PADFormer: Pose-agnostic Anomaly Detection from Sparse View Images." v1 2026-08-04. | arXiv:2608.04210 | PR-claimed (arXiv comment: "Accepted to ECCV 2026 (oral)") | Cross-view masked reconstruction from reference views exists. | Abstract only. Review lists the author as "Zhang, H. R."; arXiv lists "Hao Zhang". Verify against proceedings. |
| CrossJEPA | Perera, A., Hewagamage, K., Nazar, S., Abeywardana, K., Gallella, H., Rodrigo, R., Afham, M. "CrossJEPA: Cross-Modal Joint-Embedding Predictive Architecture for Efficient 3D Representation Learning from 2D Images." v1 2025-11-23. | arXiv:2511.18424 | Preprint | Conditioned cross-modal latent prediction exists. | **Citation error in proposal and review:** they list "Perera, A., Hewagamage, K., Mohamed, A., et al." The arXiv author list has no "Mohamed, A."; the last author is Mohamed Afham (i.e. "Afham, M."). Also, it is point-cloud to image (cross-modal), not view-to-view. |
| M2AD | Cao, Y., Cheng, Y., Xu, X., Zhang, Y., Sun, Y., Tan, Y., Zhang, Y., Huang, X., Shen, W. "Visual Anomaly Detection under Complex View-Illumination Interplay: A Large-Scale Benchmark." v1 2025-05-16. | arXiv:2505.10996; project page hustcyq.github.io/M2AD; code github.com/hustCYQ/M2AD | PR-claimed: project page and GitHub README state "accepted by Pattern Recognition" (2026-04-01), with a changed author list (adds Chao Huang). Journal page not opened. | 12 views x 10 illuminations, 999 specimens, 119,880 images. | See `DATA_AUDIT.md`: released metadata has 998 specimens / 119,760 images. Proposal cites arXiv only. |
| Real-IAD | Wang, C., Zhu, W., Gao, B.-B., Gan, Z., Zhang, J., Gu, Z., Qian, S., Chen, M., Ma, L. "Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection." CVPR 2024, pp. 22883-22892. | arXiv:2403.12580; CVF open access | PR (CVF open-access page exists; arXiv comment "accepted by CVPR2024") | 30 objects, 5 views, about 150K images. | Dataset itself not inspected (gated). |
| PAD / MAD | Zhou, Q., Li, W., Jiang, L., Wang, G., Zhou, G., Zhang, S., Zhao, H. "PAD: A Dataset and Benchmark for Pose-agnostic Anomaly Detection." 2023-10-11. | arXiv:2310.07716 | PR-claimed (arXiv comment: "Accepted by NeurIPS 2023") | Pose-agnostic AD is an established problem. | **Citation error in the review:** it lists authors "Zhou, Q., Du, Y., Tan, Y., Shen, W., & Cao, Y." and status "arXiv". The arXiv record lists Zhou, Li, Jiang, Wang, Zhou, Zhang, Zhao and NeurIPS 2023. |
| EfficientAD | Batzner, K., Heckler, L., König, R. WACV 2024, pp. 128-138. | arXiv:2303.14535 (journal_ref gives WACV pages) | PR | Efficient single-view baseline. | Consistent with proposal. |
| UniAD | You, Z., Cui, L., Shen, Y., Yang, K., Lu, X., Zheng, Y., Le, X. "A Unified Model for Multi-class Anomaly Detection." | arXiv:2206.03687 | PR-claimed (comment: NeurIPS 2022) | Restricting information flow against the "identical shortcut" is established. | Consistent. |
| CFM | Costanzino, A., Zama Ramirez, P., Lisanti, G., Di Stefano, L. "Multimodal Industrial Anomaly Detection by Crossmodal Feature Mapping." | arXiv:2312.04521 | PR-claimed (comment: CVPR 2024) | Predicted-vs-observed feature discrepancy across modalities. | Consistent. |
| PatchCore, MemAE, MNAD, I-JEPA, DINOv2, PIAD | as cited in the proposal | not re-verified in this session | not re-checked | — | **Not re-verified today.** Well-known works; treat venue/page details in the proposal as unverified by this log. |

## B. Related work found in this session (not in the proposal)

| Key | Citation | ID | Status | Relevance | Limitation of this check |
|---|---|---|---|---|---|
| MVAD | He, H., Zhang, J., Tian, G., Wang, C., Xie, L. "Learning Multi-view Anomaly Detection." 2024-07-16. | arXiv:2407.11935 | Preprint (no venue found) | Early multi-view attention fusion on Real-IAD; cited by GLAD as a baseline. | Search-result summary only. |
| PAR | Son, Y., Yun, J., Hong, J. H. "Perturb, Aggregate then Reconstruct: Consensus Aggregation and Fourier-Attended Multi-Decoders for Reconstruction-based Multi-View Anomaly Detection." 2026-11-09. | arXiv:2611.12477; DOI 10.1145/3767308.3836311 | PR-claimed (comment: ACM MM 2026) | Very recent reconstruction-based multi-view AD; "view-inconsistent anomalies" and consensus aggregation. **Must be read before any novelty claim.** | Abstract read; arXiv HTML full text keyword-screened (leak, swap, contaminat, defective/anomalous/normal view: 0 hits each). No source-swap or contamination analysis found. Not read end to end. |
| VSAD | Chen, X., Xu, X., Zheng, B., Liu, Y., Wu, Y. "Unsupervised Multi-View Visual Anomaly Detection via Progressive Homography-Guided Alignment." 2025-11-24. | arXiv:2511.18766; AAAI OJS article 37299 | PR (AAAI OJS page exists per search result; not opened) | Homography-guided cross-view alignment on Real-IAD and MANTA. | Abstract only. |
| MATCH | Kruse, M., et al. "MATCH: Flow Matching for Multi-View Anomaly Detection." | arXiv:2606.24375 | PR-claimed (ECCV 2026 poster page in search results) | Multi-view AD on Real-IAD. | Search-result only; author list not verified. |
| Multi-Flow | Kruse, M., Rosenhahn, B. "Multi-Flow: Multi-View-Enriched Normalizing Flows for Industrial Anomaly Detection." 2025-04-04. | arXiv:2504.03306 | PR-claimed (comment: VAND 3.0 workshop, CVPR 2025) | Cross-view message passing between neighbouring views. | Abstract only. |
| MVMCAD | Yu, Q., Cao, Y., Kang, Y. "Learning Multi-view Multi-class Anomaly Detection." 2025-04-30. | arXiv:2504.21294 | Preprint | Multi-view multi-class AD. | Abstract only. |
| Real-IAD Variety | (authors not verified) "Real-IAD Variety: Pushing Industrial Anomaly Detection Dataset to a Modern Era." | arXiv:2511.00540 | not checked | Follow-up dataset (160 categories); do not confuse with Real-IAD. | Search-result only. |
| MANTA | Fan et al., 2025 (as cited inside GLAD) | not verified | not checked | Second multi-view benchmark used by GLAD, GeoMAD, VSAD. Candidate third dataset. | **Not verified at all**: title, authors, venue, license unknown to this log. |

## C. Novelty position after this screen

- Nothing found so far performs the thesis's central measurement: fixed target, clean-vs-defective source swap, paired score change. GLAD (the closest work) studies the opposite direction of flow (normal cues suppressing the target's anomaly signal) and does not run a source swap.
- This is **absence of evidence in a limited screen** (4 search queries, 1 full text read). PAR (arXiv:2611.12477, four days old at access, keyword-screened only) and the few-shot "support-set contamination" literature have not been read. The claim "no prior source-swap study" must stay hedged exactly as the proposal already hedges it.
- Reference-based / few-shot AD with a defective reference: one query found no paper testing it directly (closest: adversarial robustness of the support set, arXiv:2510.13643; anomalous samples used deliberately, arXiv:2507.23712). Not conclusive.

## D. Search log

| # | Tool / query | Outcome |
|---|---|---|
| 1 | Web search: Real-IAD download, license, naming | License CC BY-NC-SA 4.0, gated, 5 views confirmed; file naming not documented in results |
| 2 | Web search: M2AD dataset download license | Project page + three Hugging Face repos found; license resolved via Hugging Face API (Apache-2.0) |
| 3 | Web search (extended): "See More, Detect Less" GLAD | arXiv:2608.25168 confirmed |
| 4 | Web search (extended): defective reference view / source swap / fixed target sensitivity | No direct match; surfaced PAR, VSAD, Multi-Flow, MVMCAD, Real-IAD MVN |
| 5 | arXiv API: 14 IDs | Metadata for sections A and B |
| 6 | arXiv HTML full text: 2608.25168 (read); 2608.26724 and 2611.12477 keyword-screened for leak / swap / contaminat / defective view / anomalous view / normal view / propagat | GLAD leakage definition and experiment list; 0 relevant hits in GeoMAD and PAR |
| 7 | Web search (extended): defective / contaminated reference in few-shot AD | No direct test found |
| 8 | Web search (extended): anomaly propagation between views, counterfactual view replacement | No direct match; surfaced MATCH |
| 9 | Web search: MVAD venue, MANTA | MVAD arXiv only; MANTA not resolved |
