# Lezione del 26 novembre 2026

Fonti consultate integralmente: 831 righe di `03_Fonti/Trascrizioni/26-11.txt` e 84 pagine di `03_Fonti/Slide/11 Self Supervised Updated.pdf`, incluse le figure e le otto note di testo. Nessuna fonte esterna. I titoli dei capitoli seguono gli argomenti; le sezioni riportano il numero stampato e le pagine fisiche delle slide. La numerazione differisce di due dopo le tre apparizioni della slide 5.

| Trascrizione | Slide stampate | Collocazione e contenuti |
|---|---|---|
| Righe 1–149 | 4–14 | Capitolo 13. Autoencoder come primo esempio, costo delle etichette, trasferimento, tassonomia, banconota, rotazioni e confronto CIFAR-10. |
| 150–272 | 15–23 | Capitolo 13. Puzzle, ambiguità delle parti, classificazione della permutazione o della posizione, coppie di patch, esempio satellitare e colorazione di fotografie storiche. |
| 273–400 | 24–33 | Capitolo 13. Frase da completare, token visibili, calciatori nell'inpainting, encoder asimmetrico, generazione di pixel, campioni audio e token. |
| 401–496 | 34–44 | Capitolo 14. Limiti dei pretesti, trasferimento, trasformazioni del gatto, punti di vista, costruzione dei positivi e dei negativi. |
| 497–635 | 45–48 | Capitolo 14. Coppie con etichette, margine, tripletta, negativo poco informativo. |
| 636–694 | 49–52 | Capitolo 14. InfoNCE ricondotta passo per passo alla cross-entropy, ruolo dei candidati e di un singolo positivo nel confronto. |
| 695–831 | 53–61 | Capitolo 15. SimCLR, due viste, encoder e proiettore, coseno, esempio del batch da 10, pseudocodice, valutazione lineare, memoria e dimensione del batch. |
| DINO è anticipato alle righe 410–413; manca una spiegazione tecnica di questi metodi nella registrazione | 62–75 | Capitoli 16–18. Materiale supplementare del PDF: Barlow Twins, reti siamesi, BYOL, DINO/DINOv2 e CLIP. |

La copertina, l'agenda e i divisori delle slide orientano la struttura. I crediti, le bibliografie e i ringraziamenti delle slide 76–82 non introducono contenuti didattici ulteriori. Saluti, pause e annunci organizzativi sul laboratorio restano fuori dal testo.

## Note e refusi

La nota «pretesto» della pagina PDF 9 chiarisce la terminologia iniziale. Le due note di pagina 30 collegano la maschera ai token e la previsione del prossimo elemento a PixelCNN e alle reti ricorrenti. Il testo distingue il compito autoregressivo dall'architettura che lo realizza. Le note delle pagine 38 e 39 aiutano a spiegare la scelta del pretesto per il dominio e le diverse viste dello stesso originale. Quelle delle pagine 47, 50 e 51 chiariscono rispettivamente «stessa classe», il massimo con zero e la forma di cross-entropy di InfoNCE.

Nei punti identificabili dal contesto, «Cypher 10» è CIFAR-10, «colonization» è colorization, «influence C» è InfoNCE, «croissant» è cross-entropy e «C-Clear» è SimCLR. Per la contrastive loss si usa il 2005 riportato nella slide 45. L’esitazione orale sul massimo della triplet loss viene risolta sia dal seguito della spiegazione sia dalla formula della slide 48. L'angolo zero corrisponde a coseno uno, come corretto subito nella registrazione. I valori circa 76% e 63% per 100 esempi sono letture del grafico della slide 14. Il confronto 2×/4× della slide 60 riguarda le varianti della rete. Il numero delle viste si ricava dallo pseudocodice della slide 59. I piccoli esempi sulle loss e sulle medie mobili esplicitano le formule del corso.

## Pagine della dispensa

| Argomento | Pagine fisiche del PDF |
|---|---|
| 13 Self-supervised learning | 293–299 |
| 14 Apprendimento contrastivo | 300–303 |
| 15 SimCLR | 304–307 |
| 16 Barlow Twins | 308–309 |
| 17 Reti siamesi e DINO | 310–312 |
| 18 CLIP | 313–314 |

PDF finale di 314 pagine. I primi dodici capitoli sono conservati nel sorgente e nel PDF. Confrontate le 49 annotazioni della copia locale e il rendering delle pagine preesistenti dal capitolo MLP in poi. Controllati navigazione, riferimenti, figure e compilazione dei nuovi capitoli.
