# CGWB 2019–2024 Groundwater Dataset Ingestion & Schema Audit

- **Total raw rows extracted:** `75,156`
- **Unique normalized States/UTs:** `33`
- **Rows with valid India coordinates (`lat ∈ [6,38], lon ∈ [68,98]`):** `74,684` (99.37%)
- **DMS coordinates parsed:** lat=`3,137`, lon=`3,135`
- **Swapped Lat/Lon rows corrected:** `295`
- **Unified output:** `D:\Mini Project\hydroscale-dc\data\raw_extracted\cgwb_2019_2024_raw.csv` (and Parquet)

## 1. Per-File Extraction Summary (2019–2024)

| Year File | Pages | Pages w/o Table | Rows Extracted | Valid India Coords | Has `Well_ID` | Has `Season` | Has `SiO2` | Has `TDS` |
|---|---:|---:|---:|---:|---|---|---|---|
| `2019.pdf` | 182 | 0 | 13,549 | 13,492 | Yes | No | 21.9% | 99.1% |
| `2020.pdf` | 96 | 0 | 6,983 | 6,798 | Yes | No | 42.0% | 61.6% |
| `2021.pdf` | 108 | 0 | 9,059 | 8,930 | Yes | No | 52.2% | 50.1% |
| `2022.pdf` | 192 | 0 | 13,600 | 13,528 | Yes | No | 0.0% | 0.0% |
| `2023.pdf` | 200 | 0 | 16,776 | 16,761 | No | No | 0.0% | 0.0% |
| `2024.pdf` | 163 | 0 | 15,189 | 15,175 | No | Yes | 39.2% | 90.8% |

## 2. Parameter Availability & BDL Summary (All Years Combined)

| Parameter | Valid Count | Valid (%) | BDL / `<x` Count | Missing | Unparseable |
|---|---:|---:|---:|---:|---:|
| `ph` | 72,559 | 96.54% | 0 | 2,580 | 17 |
| `ec` | 72,565 | 96.55% | 0 | 2,591 | 0 |
| `tds` | 36,062 | 47.98% | 0 | 39,094 | 0 |
| `co3` | 69,540 | 92.53% | 1,504 | 4,112 | 0 |
| `hco3` | 72,559 | 96.54% | 0 | 2,597 | 0 |
| `total_alk` | 11,461 | 15.25% | 0 | 63,694 | 1 |
| `cl` | 72,563 | 96.55% | 0 | 2,593 | 0 |
| `so4` | 71,746 | 95.46% | 502 | 2,907 | 1 |
| `no3` | 70,576 | 93.91% | 427 | 4,152 | 1 |
| `po4` | 38,664 | 51.44% | 4,459 | 31,414 | 619 |
| `th` | 72,564 | 96.55% | 0 | 2,592 | 0 |
| `ca` | 72,561 | 96.55% | 0 | 2,595 | 0 |
| `mg` | 72,537 | 96.52% | 24 | 2,595 | 0 |
| `na` | 72,565 | 96.55% | 0 | 2,591 | 0 |
| `k` | 72,511 | 96.48% | 51 | 2,594 | 0 |
| `f` | 71,956 | 95.74% | 241 | 2,958 | 1 |
| `sio2` | 16,587 | 22.07% | 1 | 58,568 | 0 |

## 3. Sample Counts by State/UT and Year

| State / UT | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Madhya Pradesh | 1,194 | 1,032 | 1,153 | 1,139 | 1,103 | 1,191 | 6,812 |
| Odisha | 1,240 | 783 | 715 | 1,274 | 1,529 | 1,077 | 6,618 |
| Maharashtra | 1,049 | 116 | 104 | 1,358 | 1,567 | 1,414 | 5,608 |
| Uttar Pradesh | 817 | 217 | 841 | 866 | 1,387 | 1,297 | 5,425 |
| Tamil Nadu | 1,208 | 113 | 620 | 1,173 | 916 | 599 | 4,629 |
| Chhattisgarh | 915 | 590 | 856 | 670 | 783 | 506 | 4,320 |
| West Bengal | 718 | 771 | 511 | 556 | 959 | 584 | 4,099 |
| Rajasthan | 650 | 640 | 774 | 809 | 630 | 324 | 3,827 |
| Haryana | 447 | 420 | 463 | 469 | 879 | 990 | 3,668 |
| Andhra Pradesh | 594 | 0 | 55 | 932 | 1,149 | 666 | 3,396 |
| Telangana | 343 | 0 | 139 | 876 | 1,150 | 787 | 3,295 |
| Punjab | 302 | 323 | 330 | 343 | 922 | 1,062 | 3,282 |
| Karnataka | 818 | 146 | 0 | 869 | 438 | 822 | 3,093 |
| Gujarat | 544 | 601 | 565 | 395 | 632 | 297 | 3,034 |
| Bihar | 640 | 186 | 277 | 514 | 808 | 578 | 3,003 |
| Kerala | 351 | 0 | 351 | 320 | 342 | 730 | 2,094 |
| Jharkhand | 392 | 150 | 132 | 248 | 397 | 288 | 1,607 |
| Assam | 265 | 174 | 232 | 161 | 155 | 534 | 1,521 |
| Jammu & Kashmir | 314 | 214 | 248 | 273 | 250 | 134 | 1,433 |
| Uttarakhand | 186 | 198 | 206 | 199 | 207 | 372 | 1,368 |
| Tripura | 135 | 98 | 90 | 67 | 81 | 167 | 638 |
| Himachal Pradesh | 120 | 90 | 138 | 0 | 171 | 117 | 636 |
| Delhi | 63 | 66 | 79 | 0 | 103 | 127 | 438 |
| Andaman & Nicobar Islands | 95 | 0 | 110 | 0 | 113 | 58 | 376 |
| Meghalaya | 51 | 27 | 44 | 33 | 39 | 120 | 314 |
| Nagaland | 2 | 2 | 0 | 8 | 6 | 204 | 222 |
| Arunachal Pradesh | 3 | 20 | 18 | 17 | 12 | 61 | 131 |
| Goa | 71 | 0 | 0 | 0 | 16 | 16 | 103 |
| Chandigarh | 10 | 6 | 8 | 1 | 8 | 16 | 49 |
| Dadra & Nagar Haveli and Daman & Diu | 12 | 0 | 0 | 14 | 17 | 1 | 44 |
| Puducherry | 0 | 0 | 0 | 16 | 4 | 14 | 34 |
| Mizoram | 0 | 0 | 0 | 0 | 3 | 28 | 31 |
| Manipur | 0 | 0 | 0 | 0 | 0 | 8 | 8 |

## 4. Season Breakdown (Where Reported)

| Season | Count |
|---|---:|
| Not Specified | 59,967 |
| Pre-Monsoon | 7,794 |
| Post-Monsoon | 7,395 |
