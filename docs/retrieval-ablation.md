# Retrieval ablation

150 gold questions · embedder `hashing` (384d) · store `memory` · k ∈ {3, 8}.

`doc_recall@k`: the gold document is among the k passages. `section_recall@k`: a passage from the gold document *and* its gold section is among the k (over questions with a gold section). MRR uses the rank of the first such passage. `scope accuracy`: questions where scoping picked the gold document or stayed open.

| Mode | Scoped | k | n | doc_recall@k | section_recall@k (n) | MRR | section MRR | mean candidates | scope accuracy |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vector | yes | 3 | 150 | 0.953 | 0.742 (147) | 0.943 | 0.608 | 3.00 | 0.973 |
| vector | yes | 8 | 150 | 0.967 | 0.912 (147) | 0.946 | 0.639 | 8.00 | 0.973 |
| vector | no | 3 | 150 | 0.840 | 0.578 (147) | 0.768 | 0.486 | 3.00 | – |
| vector | no | 8 | 150 | 0.960 | 0.735 (147) | 0.791 | 0.516 | 8.00 | – |
| keyword | yes | 3 | 150 | 0.973 | 0.884 (147) | 0.962 | 0.780 | 2.97 | 0.973 |
| keyword | yes | 8 | 150 | 0.973 | 0.939 (147) | 0.962 | 0.792 | 7.32 | 0.973 |
| keyword | no | 3 | 150 | 0.993 | 0.857 (147) | 0.937 | 0.743 | 3.00 | – |
| keyword | no | 8 | 150 | 1.000 | 0.939 (147) | 0.938 | 0.759 | 7.99 | – |
| hybrid | yes | 3 | 150 | 0.967 | 0.878 (147) | 0.957 | 0.739 | 3.00 | 0.973 |
| hybrid | yes | 8 | 150 | 0.973 | 0.939 (147) | 0.958 | 0.752 | 8.00 | 0.973 |
| hybrid | no | 3 | 150 | 0.953 | 0.762 (147) | 0.890 | 0.656 | 3.00 | – |
| hybrid | no | 8 | 150 | 0.993 | 0.878 (147) | 0.898 | 0.678 | 8.00 | – |

## By category — hybrid, scoped, k=8

| Category | n | doc_recall | section_recall (n) |
| --- | ---: | ---: | ---: |
| amount | 43 | 0.954 | 0.907 (43) |
| boolean | 4 | 1.000 | 1.000 (4) |
| clause | 34 | 1.000 | 0.971 (34) |
| date | 8 | 1.000 | 1.000 (6) |
| duration | 29 | 0.966 | 0.966 (29) |
| list | 6 | 1.000 | 0.833 (6) |
| party | 7 | 1.000 | 0.833 (6) |
| percentage | 19 | 0.947 | 0.947 (19) |
