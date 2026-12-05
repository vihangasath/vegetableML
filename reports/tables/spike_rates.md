# Spike rate by threshold (Train block only)

Share of labelled Train rows where price in 5 trading days > threshold x trailing 20-day median. Target range: 8%-20% overall.

| item    |   n_rows |   1.20 |   1.30 |   1.50 |
|:--------|---------:|-------:|-------:|-------:|
| Beans   |     1935 |  0.296 |  0.229 |  0.142 |
| Brinjal |     1947 |  0.326 |  0.268 |  0.177 |
| Cabbage |     1944 |  0.298 |  0.247 |  0.176 |
| Carrot  |     1930 |  0.279 |  0.213 |  0.125 |
| Pumpkin |     1938 |  0.342 |  0.272 |  0.175 |
| Tomato  |     1944 |  0.368 |  0.319 |  0.238 |
| ALL     |    11638 |  0.318 |  0.258 |  0.172 |

**Configured threshold:** 1.50 -> overall rate 17.2%. **Rule-based choice:** 1.50.

## Rows and spike rate per split (threshold 1.50)

| split   |   rows |   spike_rate |
|:--------|-------:|-------------:|
| calib   |    678 |        0.068 |
| embargo |     54 |        0.315 |
| test    |    738 |        0.225 |
| train   |  11638 |        0.172 |
