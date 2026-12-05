# Conformal coverage on Test (EBM regressor)

|   target | method   |   coverage |   mean_width_ratio |   mean_width_rs |   winkler |
|---------:|:---------|-----------:|-------------------:|----------------:|----------:|
|    0.800 | static   |      0.775 |              0.802 |         179.766 |     1.176 |
|    0.800 | adaptive |      0.801 |              0.843 |         190.863 |     1.182 |
|    0.900 | static   |      0.890 |              1.050 |         239.903 |     1.403 |
|    0.900 | adaptive |      0.900 |              1.088 |         252.711 |     1.420 |

Static coverage by item:

|         |   0.8 |   0.9 |
|:--------|------:|------:|
| Beans   | 0.805 | 0.894 |
| Brinjal | 0.748 | 0.902 |
| Cabbage | 0.862 | 0.943 |
| Carrot  | 0.911 | 0.967 |
| Pumpkin | 0.789 | 0.943 |
| Tomato  | 0.537 | 0.691 |
