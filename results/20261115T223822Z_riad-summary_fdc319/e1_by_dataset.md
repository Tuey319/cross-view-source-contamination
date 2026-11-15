| category | res | encoder | model | stratum | n_ids | effect | ci_lo | ci_hi | noise | target_defect_effect | effect_pct_of_tde | noise_pct_of_tde | excludes_zero | gate_all_seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| audiojack | 256 | dinov2 | unrestricted | suppression (defective target) | 107 | 0.0001 | -0.0002 | 0.0005 | 0.0033 | 0.0495 | 0.2797 | 6.6823 | False | PASS |
| audiojack | 256 | dinov2 | unrestricted | false alarm (defect-free target) | 135 | -0.0000 | -0.0004 | 0.0004 | 0.0033 | 0.0495 | -0.0358 | 6.6823 | False | PASS |
| audiojack | 256 | dinov2 | prototype | suppression (defective target) | 107 | 0.0001 | -0.0002 | 0.0004 | 0.0030 | 0.0413 | 0.1442 | 7.2257 | False | PASS |
| audiojack | 256 | dinov2 | prototype | false alarm (defect-free target) | 135 | -0.0000 | -0.0002 | 0.0002 | 0.0030 | 0.0413 | -0.0648 | 7.2257 | False | PASS |
| audiojack | 256 | ijepa | unrestricted | suppression (defective target) | 107 | 0.0005 | -0.0015 | 0.0023 | 0.0162 | 0.0624 | 0.7918 | 25.9615 | False | PASS |
| audiojack | 256 | ijepa | unrestricted | false alarm (defect-free target) | 135 | 0.0018 | -0.0000 | 0.0035 | 0.0162 | 0.0624 | 2.8481 | 25.9615 | False | PASS |
| audiojack | 256 | ijepa | prototype | suppression (defective target) | 107 | 0.0020 | 0.0009 | 0.0032 | 0.0120 | 0.0545 | 3.6859 | 22.0528 | True | PASS |
| audiojack | 256 | ijepa | prototype | false alarm (defect-free target) | 135 | -0.0004 | -0.0013 | 0.0004 | 0.0120 | 0.0545 | -0.8035 | 22.0528 | False | PASS |
| audiojack | 512 | dinov2 | unrestricted | suppression (defective target) | 107 | 0.0003 | 0.0000 | 0.0007 | 0.0033 | 0.0449 | 0.7262 | 7.2449 | True | PASS |
| audiojack | 512 | dinov2 | unrestricted | false alarm (defect-free target) | 135 | 0.0000 | -0.0004 | 0.0005 | 0.0033 | 0.0449 | 0.0595 | 7.2449 | False | PASS |
| audiojack | 512 | dinov2 | prototype | suppression (defective target) | 107 | 0.0001 | -0.0002 | 0.0004 | 0.0032 | 0.0339 | 0.2631 | 9.5384 | False | PASS |
| audiojack | 512 | dinov2 | prototype | false alarm (defect-free target) | 135 | -0.0001 | -0.0004 | 0.0002 | 0.0032 | 0.0339 | -0.4114 | 9.5384 | False | PASS |
| mint | 256 | dinov2 | unrestricted | suppression (defective target) | 233 | -0.0002 | -0.0004 | 0.0001 | 0.0032 | 0.0237 | -0.6746 | 13.3514 | False | PASS |
| mint | 256 | dinov2 | unrestricted | false alarm (defect-free target) | 334 | 0.0000 | -0.0003 | 0.0003 | 0.0032 | 0.0237 | 0.1123 | 13.3514 | False | PASS |
| mint | 256 | dinov2 | prototype | suppression (defective target) | 233 | -0.0000 | -0.0002 | 0.0001 | 0.0028 | 0.0189 | -0.0802 | 14.8066 | False | PASS |
| mint | 256 | dinov2 | prototype | false alarm (defect-free target) | 334 | 0.0001 | -0.0001 | 0.0004 | 0.0028 | 0.0189 | 0.6288 | 14.8066 | False | PASS |
| porcelain_doll | 256 | dinov2 | unrestricted | suppression (defective target) | 152 | -0.0001 | -0.0004 | 0.0001 | 0.0024 | 0.0500 | -0.2844 | 4.8955 | False | PASS |
| porcelain_doll | 256 | dinov2 | unrestricted | false alarm (defect-free target) | 181 | 0.0001 | -0.0001 | 0.0003 | 0.0024 | 0.0500 | 0.1944 | 4.8955 | False | PASS |
| porcelain_doll | 256 | dinov2 | prototype | suppression (defective target) | 152 | -0.0001 | -0.0002 | 0.0000 | 0.0015 | 0.0418 | -0.1994 | 3.5533 | False | PASS |
| porcelain_doll | 256 | dinov2 | prototype | false alarm (defect-free target) | 181 | -0.0001 | -0.0001 | 0.0000 | 0.0015 | 0.0418 | -0.1596 | 3.5533 | False | PASS |
| switch | 256 | dinov2 | unrestricted | suppression (defective target) | 168 | 0.0001 | 0.0001 | 0.0001 | 0.0006 | 0.0817 | 0.1238 | 0.7038 | True | PASS |
| switch | 256 | dinov2 | unrestricted | false alarm (defect-free target) | 103 | 0.0000 | -0.0000 | 0.0001 | 0.0006 | 0.0817 | 0.0313 | 0.7038 | False | PASS |
| switch | 256 | dinov2 | prototype | suppression (defective target) | 168 | 0.0000 | 0.0000 | 0.0001 | 0.0008 | 0.0683 | 0.0471 | 1.2337 | True | PASS |
| switch | 256 | dinov2 | prototype | false alarm (defect-free target) | 103 | -0.0000 | -0.0001 | 0.0000 | 0.0008 | 0.0683 | -0.0690 | 1.2337 | False | PASS |
| wooden_beads | 256 | dinov2 | unrestricted | suppression (defective target) | 141 | -0.0004 | -0.0007 | -0.0000 | 0.0056 | 0.0334 | -1.1254 | 16.8142 | True | PASS |
| wooden_beads | 256 | dinov2 | unrestricted | false alarm (defect-free target) | 185 | -0.0003 | -0.0009 | 0.0003 | 0.0056 | 0.0334 | -0.9521 | 16.8142 | False | PASS |
| wooden_beads | 256 | dinov2 | prototype | suppression (defective target) | 141 | -0.0002 | -0.0004 | 0.0000 | 0.0044 | 0.0347 | -0.6393 | 12.6962 | False | PASS |
| wooden_beads | 256 | dinov2 | prototype | false alarm (defect-free target) | 185 | 0.0003 | -0.0001 | 0.0007 | 0.0044 | 0.0347 | 0.7714 | 12.6962 | False | PASS |