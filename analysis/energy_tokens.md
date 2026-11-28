# Net energy vs generated tokens (Jetson, 32k runs, MAXN_SUPER, 100 problems each)

Linear fit E = a + b·n; quadratic fit E = a + b·n + c·n², marginal cost dE/dn at n = 2k and 30k tokens.

| panel | config | n | slope b (mJ/token) | intercept a (J) | R² | marginal at 2k (mJ/token) | marginal at 30k (mJ/token) |
|---|---|---|---|---|---|---|---|
| a | BF16 | 100 | 823.3 | -201 | 0.9994 | 759.7 | 889.9 |
| a | Q4_K_M | 100 | 391.3 | -199 | 0.9973 | 331.2 | 460.9 |
| a | Q3_K_M | 100 | 417.6 | -209 | 0.9981 | 353.8 | 481.8 |
| b | 1.5B Q4_K_M | 100 | 391.3 | -199 | 0.9973 | 331.2 | 460.9 |
| b | 7B Q4_K_M | 100 | 1482.1 | -345 | 0.9993 | 1363.3 | 1620.2 |
