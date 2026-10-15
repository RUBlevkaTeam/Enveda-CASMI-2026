<!-- scripts/prepare_kaggle_recall.py (kratosyan/casmi-pseudo-recall): есть ли ответы псевдотеста в источниках кандидатов E006. -->

## Полнота источников кандидатов E006 на псевдотесте: 141 молекул

- разобрано 140; исключены: {'markush': 1}
- ключ метрики из answers.csv совпал с пересчитанным: 140/140
- соли (несколько фрагментов; ключ включает противоион, однофрагментные кандидаты не совпадут): 7 ['p_b2b60f', 'p_f25ac2', 'p_b6cc16', 'p_20eaef', 'p_5ea1de', 'p_bcee19', 'p_b9e4d3']
- |мишень E006 − масса ответа|, ppm: медиана 0.04, макс 3.70, > 10 ppm: 0

| источник | есть (ключ метрики в окне ±10 ppm) | хранимый ключ: метрика / таутомер / IK14 | только хранимый ключ | окно у ответа: медиана | изомеров той же формулы: медиана | фильтр скелета: проверено / пропусков |
|---|---|---|---|---|---|---|
| пул v2 (Engine 1) | 116 (83%) | 116 / 116 / 108 | 0 | 11 | 2 | 357 / 0 |
| COCONUT (Engine 2) | 112 (80%) | 105 / 105 / 112 | 0 | 9 | 1 | 266 / 0 |
| ChEBI/LIPID MAPS (Engine 2) | 0 (0%) | 0 / 0 / 0 | 0 | 0 | 0 | 21 / 0 |
| PubChem tier | 126 (90%) | 0 / 0 / 0 | 0 | 437 | 16 | 4325 / 0 |
| любой источник | 130 (93%) |  |  |  |  |  |
| нигде (ABSENT) | 10 (7%) |  |  |  |  |  |

Первый источник (пул → COCONUT → ChEBI/LM → PubChem в окне мишени): pool 116, pc 14, absent 10
- только PubChem (нет в пуле/COCONUT/ChEBI-LM): 14; из них ранг популярности в окне ≤ 200: 3, окно > 5000: 6
- окно PubChem вокруг мишени: медиана 437, p90 4850, макс 17869; окон > 5000 (первый проход по ECFP режет): 14

| molecule_id | вкладчик | окно у мишени | изомеров формулы | ранг популярности |
|---|---|---|---|---|
| p_ff4701 | Qingdao_University | 4403 | 24 | 413 |
| p_c2fe88 | Qingdao_University | 17869 | 206 | 438 |
| p_ca24a6 | Qingdao_University | 3375 | 28 | 918 |
| p_498c40 | Qingdao_University | 7800 | 214 | 745 |
| p_0de7d0 | Qingdao_University | 4574 | 27 | 2818 |
| p_f3b503 | Qingdao_University | 7749 | 26 | 1251 |
| p_3f6c54 | MLU | 106 | 38 | 43 |
| p_b0c512 | EAWAG | 4829 | 263 | 1400 |
| p_3318ae | Qingdao_University | 13327 | 117 | 7461 |
| p_b9b393 | Qingdao_University | 2717 | 150 | 250 |
| p_0632e5 | Qingdao_University | 5036 | 215 | 536 |
| p_b3a08c | Qingdao_University | 274 | 9 | 30 |
| p_1a6bf6 | Qingdao_University | 5308 | 356 | 147 |
| p_b210b8 | Qingdao_University | 3489 | 166 | 2007 |

### По вкладчикам

| вкладчик | N | pool | coco | bio | pc | любой | нигде |
|---|---|---|---|---|---|---|---|
| EAWAG | 84 | 83 | 83 | 0 | 84 | 84 | 0 |
| MLU | 35 | 33 | 29 | 0 | 30 | 34 | 1 |
| Qingdao_University | 13 | 0 | 0 | 0 | 12 | 12 | 1 |
| mFam | 7 | 0 | 0 | 0 | 0 | 0 | 7 |
| RIKEN | 1 | 0 | 0 | 0 | 0 | 0 | 1 |

### Нет ни в одном источнике

| molecule_id | вкладчик | формула | масса | изомеров в PubChem-окне | SMILES |
|---|---|---|---|---|---|
| p_b2b60f | mFam | C24H48NaO9P | 534.2934 | 0 | [H]OC([H])([H])C([H])(O[H])C([H])([H])OP(=O)([O-])OC([H])([H])C([H])(O[H])C([H])([H])OC(=O |
| p_f25ac2 | mFam | C22H44NaO9P | 506.2621 | 0 | [H]OC([H])([H])C([H])(O[H])C([H])([H])OP(=O)([O-])OC([H])([H])C([H])(O[H])C([H])([H])OC(=O |
| p_b6cc16 | mFam | C19H27NaO5S | 390.1477 | 0 | [H]C2=C1C([H])([H])C([H])(OS(=O)(=O)[O-])C([H])([H])C([H])([H])C1(C([H])([H])[H])C3([H])(C |
| p_20eaef | mFam | C22H28ClNaO6 | 446.1472 | 0 | O[C@@H]1[C@H](C/C=C\CCCC([O-])=O)[C@@H](/C=C/[C@@H](O)COC2=CC=CC(Cl)=C2)[C@H](O)C1.[Na+] |
| p_3c106d | Qingdao_University | C3H8FO3P | 142.0195 | 0 | CCCOP(=O)(O)F |
| p_5ea1de | mFam | C24H46NaO9P | 532.2777 | 0 | [H]OC([H])([H])C([H])(O[H])C([H])([H])OP(=O)([O-])OC([H])([H])C([H])(O[H])C([H])([H])OC(=O |
| p_630d20 | MLU | C75H121N11O36 | 1751.7976 | 0 | O=C(NC(C(O)C)C(NC(C(C)O)C(NC(C(C)O)C(NC(C(N/C(C(N[C@H](C(NCC(N(C(C(N[C@H](CCC(N)=O)C(O)=O) |
| p_bcee19 | mFam | C20H40NaO9P | 478.2308 | 0 | [Na+].[H]OC([H])([H])C([H])(O[H])C([H])([H])OP(=O)([O-])OC([H])([H])C([H])(O[H])C([H])([H] |
| p_b9e4d3 | mFam | C24H29NaO5 | 420.1913 | 0 | O[C@H]1C(/C=C/[C@@H](O)C(C)CC#CC)[C@@H](C(C=CC=C2CCCC([O-])=O)=C2O3)[C@@H]3C1.[Na+] |
| p_3bb8a0 | RIKEN | C15H10O4 | 254.0579 | 735 | OC1=CC=C(C=C1)C1=[O+]C2=CC(O)=CC([O-])=C2C=C1 |
