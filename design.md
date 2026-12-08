# Design

**Overview.** A 16-d shared space: 8 dims from an SVD block, 7 from a cosine-trained block, 1 explicit "IPO axis". The first two blocks are row-normalised and weighted sqrt(0.65) and sqrt(0.35), so cosine on the 16 numbers is a fixed blend of three components. Nothing else enters scoring.

**Data and cutoff.** Only `holdings.csv`/`filings.csv` rows with `filing_date` <= 2026-03-02 (all 2025 quarters; last filing 2026-02-27), selected by `filing_date`. Positions are binarised; dollar weighting was worse (SVD-only backtest Test 1/3: 0.87/0.58 versus 0.92/0.62). My environment had no internet or approved-model weights, so no outside data was used and there is no `external.parquet` (see Limits).

**Missing holdings.** A missing row is unobserved, not dislike. Matrix A = recency-weighted (0.5, 0.75, 1.0) average of the Q2-Q4 indicators, floored at 0.5 for stocks held earlier in the window but dropped (scoring unheld stocks by earlier holding gave Test 3 AUC 0.62 versus 0.54 for popularity). The cosine block uses soft labels (held 1, earlier-held 0.5, else 0), positives weighted x3, and zero weight for non-filers and not-yet-listed stocks.

**Blocks.** SVD (8 dims): truncated SVD of A / sqrt(row sum x column sum); investors U S^0.5, stocks V S^0.5. Cosine (7 dims): weighted logistic loss on 6 cos(u_i, v_j) + b with L2 penalties, v_j = E_j + W x_j, E_j free only for stocks with history; full-batch Adam, 1,500 steps, seed 0. IPO axis (1 dim, weight 2): stock = IPO flag; investor = sqrt(number of 2025 listings held in the last two reports), scaled to [0,1].

**New listings.** The 44 stocks listed in 2026 have no holdings, and the supplied files give only name, CIK and dates. Their features x_j are the IPO flag and one date feature, g = z-scored log(1 + days between listing and the first quarter-end on or after it), the date at which ownership is reported. SVD-block vectors come from a ridge fit of existing stocks' vectors on [1, IPO flag, g]; cosine-block vectors are W x_j; the IPO axis is on. So all 2026 listings share an "IPO prototype" aimed at investors who bought 2025 listings (investor score = number of other 2025 listings held: AUC 0.86 for Test 1), shifted by g. A plausible but unverified mechanism: shortly listed stocks are held by allocation recipients, longer-listed ones also by aftermarket buyers. g spans about 0-91 days for both 2025 and 2026 listings, so it is not extrapolated. Listings with equal g get equal vectors and tie in Test 2.

**Features tested for Test 2.** I hid a random quarter of the 53 listings of 2025H2 (no history), rebuilt, and scored Test 1/2 on them (22 listings, 35 pairs, 5 fold seeds); all variants use only `companies.csv`.

| Feature added for listings | Test 1 | Test 2 |
|---|---|---|
| IPO flag only | 0.896 | 0.50 |
| Name keywords | 0.852 | 0.52 |
| CIK (several forms) | 0.88-0.89 | 0.53-0.62 |
| Listing date | 0.878 | 0.63 |
| Ticker length, foreign/bio/fin/tech name flags | 0.89-0.90 | 0.48-0.53 |
| **g, days in market (final)** | **0.898** | **0.61** |

I rejected CIK and listing date: both proxy registration or listing time, results swung 0.52-0.62 across forms, 21 of the 44 2026 CIKs exceed every 2025 CIK and all 2026 dates lie outside the training range, so they would be extrapolated. g is bounded, and its gain held in a forward test (train on Q1-Q3 listings, score Q4 listings): Test 2 0.55-0.59, Test 1 and 3 unchanged. In a permutation test (g shuffled among listings, 24 draws) shuffled Test 2 averaged 0.51 (sd 0.04) and 1 in 24 reached the observed 0.576 on the same seeds. The effect looks real but modest.

**Dimensions.** The count is fixed at 16. SVD/cosine splits (4/12 to 12/4) and blend weights 0.5-0.8 gave Test 1 0.86-0.92 and Test 3 0.63-0.66; unnormalised SVD hurt Test 1 (0.81-0.84). The IPO axis, replacing one cosine dim, raised Test 1 by about 0.01 in both designs, Test 3 unchanged.

**Backtest (no leakage).** Simulated date 2025-11-14: reports filed by then, Q1-Q3 for training; stocks listed in Q4 2025 play the 2026 listings, scored on Q4 holdings. Test 3 asks which Q3-traded stocks an investor newly holds in Q4. Final: Test 1 0.907 (6 listings with >=3 holders; 0.910 with 9), Test 2 0.57 (0.55 with 9), Test 3 0.658. Version without g: 0.905/0.50/0.658.

**Limits.** Samples are small; Test 3 looks one quarter ahead; the corporate-action exclusion cannot be applied. SIC or prospectus text would be the real fix for Test 2: `make_vectors.py` accepts an `external.parquet` of SIC/SEC-office features and `--coldstart` re-runs the hide-and-predict test.
