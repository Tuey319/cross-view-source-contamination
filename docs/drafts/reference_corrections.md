# Reference corrections for the proposal and literature review

Checked 2026-11-16 against arXiv abstract pages, the authors' repositories and the arXiv full text (details and URLs in `docs/LITERATURE_LOG.md`). The PDFs cannot be edited here; apply these to the source documents. APA 7 style as in the originals.

## Errors to fix

| # | Document | Entry | Problem | Corrected reference |
|---|---|---|---|---|
| 1 | Proposal and review | CrossJEPA | Author list wrong: "Mohamed, A." does not exist on the paper; the last author is Mohamed Afham. | Perera, A., Hewagamage, K., Nazar, S., Abeywardana, K., Gallella, H., Rodrigo, R., & Afham, M. (2025). CrossJEPA: Cross-modal joint-embedding predictive architecture for efficient 3D representation learning from 2D images. *arXiv*. https://arxiv.org/abs/2511.18424 |
| 2 | Review | PAD (Zhou et al., 2023) | Author list and title wrong, venue missing. | Zhou, Q., Li, W., Jiang, L., Wang, G., Zhou, G., Zhang, S., & Zhao, H. (2023). PAD: A dataset and benchmark for pose-agnostic anomaly detection. In *Advances in Neural Information Processing Systems* (Vol. 36). https://arxiv.org/abs/2310.07716 |
| 3 | Review | PADFormer | Author "Zhang, H. R." is "Zhang, H." on arXiv. ECCV status is self-reported (arXiv comment "Accepted to ECCV 2026 (oral)"); no proceedings page found yet. | Wang, R., Qian, Y., Yu, F., Lu, Y., Wang, D., Zhang, H., & Huang, J. (2026). PADFormer: Pose-agnostic anomaly detection from sparse view images. In *European Conference on Computer Vision* (accepted; oral). https://arxiv.org/abs/2608.04210 |

## Status updates (not errors, but the citation can be more precise)

| # | Entry | Current | Suggested |
|---|---|---|---|
| 4 | GLAD (Chen et al., 2026a) | arXiv | The arXiv HTML carries an ACM MM '26 proceedings header and DOI 10.1145/3767308.3835123, but the ACM DL page could not be opened and the arXiv record has no journal reference. Option: keep arXiv and add "To appear in *Proceedings of the 34th ACM International Conference on Multimedia (MM '26)*". Confirm on ACM DL before final submission. |
| 5 | M2AD (Cao et al., 2025) | arXiv | The authors' GitHub README states acceptance by *Pattern Recognition* (2026-04-01), with a slightly different author list (adds Chao Huang). No volume, pages or DOI found. Keep arXiv until the journal record appears; then switch to the journal version and its author list. |
| 6 | PIAD (Yang et al., 2025) | CVPR 2025, pp. 4734-4743 | Not verified (CVF page blocked automated access). Check by hand. |

## Suggested additions (found in the 2026-11-16 screen)

- Son, Y., Yun, J., & Hong, J. H. (2026). Perturb, aggregate then reconstruct: Consensus aggregation and Fourier-attended multi-decoders for reconstruction-based multi-view anomaly detection. In *Proceedings of the 34th ACM International Conference on Multimedia (MM '26)*. https://doi.org/10.1145/3767308.3836311 (arXiv:2611.12477). Relevance: closest recent multi-view reconstruction method; tests missing views, not defective ones.
- Cho, J., Bang, J., & Kim, T. (2027). Embedding predictive adaptation and refinement for multi-modal industrial anomaly detection. In *IEEE/CVF Winter Conference on Applications of Computer Vision* (accepted). https://arxiv.org/abs/2611.09521. Relevance: JEPA-style encoder adaptation for IAD already exists; needed before any "JEPA for anomaly detection" novelty claim.
- Fan, L., et al. (2025). MANTA: A large-scale multi-view and visual-text anomaly detection dataset for tiny objects. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition* (pp. 25518-25527). https://arxiv.org/abs/2412.04867. Complete the author list from the CVF page.

## Wording note

The proposal should say explicitly that GLAD's "leakage" is normal cues from intact views reconstructing anomalous regions, while this thesis studies the reverse (a defective source view influencing a target's score), and that EPAR uses JEPA within one image, while the thesis's JEPA-style predictor is conditioned across views.
