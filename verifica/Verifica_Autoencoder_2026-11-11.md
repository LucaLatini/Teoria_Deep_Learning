# Stesura sugli autoencoder del 11 novembre 2026

## Fonti e perimetro

Il capitolo 7 è stato redatto direttamente in `Dispensa_Deep_Learning.tex` usando `03_Fonti/Slide/Autoencoders.pdf` e `03_Fonti/Trascrizioni/11-11.txt`. Il file della trascrizione nominato nell'incarico come `11-10.txt` è stato identificato nella nuova trascrizione `11-11.txt`, coerente con la data della lezione. Nessuna fonte è stata rinominata.

La trascrizione, di 41.425 caratteri decodificati, è stata letta integralmente. Il PDF delle slide ha 37 pagine e numerazione stampata coincidente. Le slide sono state lette anche visivamente. La parte didattica arriva alla slide 36, seguita dai ringraziamenti della slide 37. La slide 20 contiene un'annotazione, conservata usando la slide intera.

| Slide | Contenuti integrati |
|---|---|
| 4-8 | Apprendimento senza etichette, costo delle annotazioni, video e sensori a 100 Hz, regolarità nei dati e pre-training. Collegamento orale con previsione del token e successivo uso di dati annotati. |
| 10-12 | MNIST e Fashion-MNIST, conteggio binario, analogia con lettere casuali, spazio ambiente e manifold. |
| 13-17 | Dimensione, sparsità, indipendenza, PCA e caso lineare con bottleneck. |
| 19-20 | Encoder, codice, decoder, architetture possibili e loss di ricostruzione. |
| 20-23 | Identità, spiegazione orale del collasso sulla media, bottleneck undercomplete e memorizzazione mediante l'indice del campione. |
| 25-26 | Compromesso fra capacità, ricostruzione e regolarizzazione. |
| 27-29 | Penalità L1 sul codice, rappresentazione overcomplete e dizionario. Esempi di albero, automobile e persona e necessità di rappresentarne anche la disposizione. |
| 30-31 | Corruzione, target pulito, rumore gaussiano o dropout, interpretazione del campo di correzione. Chiarimento orale finale sulla possibilità di collasso. |
| 32 | Anomaly detection e casi orali di automobile rispetto alle cifre, piastrelle con crepe e vibrazioni di motori. |
| 33-35 | Penalità sul Jacobiano, significato delle derivate, rotazioni della cifra 2, direzioni tangenti e stabilità locale. |
| 36 | Uso delle feature per clustering e classificazione con poche etichette. Collegamento ai VAE annunciati per la lezione successiva. |

Il grafico ISOMAP della slide 8 e il risultato specifico sul sottospazio PCA della slide 17 sono segnalati come dettagli delle slide. La derivazione dell'algoritmo ISOMAP e la dimostrazione generale del risultato PCA non sono aggiunte. Il riepilogo della slide 36 è integrato nelle sezioni pertinenti. L'annuncio dei VAE resta un collegamento, senza anticipare le loro derivazioni.

## Precisazioni locali alle fonti

Le formulazioni problematiche sono riconoscibili accanto alle precisazioni nel capitolo. In particolare sono chiariti lo scambio fra supervised e unsupervised nella trascrizione, la differenza fra 784 coordinate e 2^784 configurazioni, l'assenza di correlazione della PCA rispetto all'indipendenza statistica e la libertà di riscalare il codice di un autoencoder lineare.

La discussione sul bottleneck distingue la memorizzazione di esempi finiti dall'idea orale di spostare arbitrariamente il codice all'interno di una rete fissata. La nota L1 distingue norma, conteggio delle componenti non nulle e sottogradiente. Per il denoising è mantenuto il chiarimento finale sul collasso e viene esplicitato che il rumore a media zero conserva la media in aspettativa. Le note su anomaly detection, contrazione e convessità circoscrivono le rispettive interpretazioni senza introdurre nuovi argomenti.

Le formule aggiuntive rendono esplicite operazioni già descritte nei materiali, come proiezione PCA, media dei target, aspettativa sul rumore e Jacobiano. Gli esempi numerici scelti per decodificare queste formule sono presentati come esempi esplicativi, distinguendoli dai risultati o dai dati della lezione. Nessuna fonte web è stata usata per ampliare il programma.

## Conservazione e verifiche

Il corpo dei precedenti sei capitoli è conservato byte per byte. Copertina, indice generale e metadati del PDF includono il nuovo argomento. È stato aggiunto il supporto `needspace` per tenere due titoli del nuovo capitolo insieme all'inizio della relativa spiegazione. Il nuovo capitolo contiene 11 sezioni, 27 sottosezioni, 140 oggetti matematici rilevati dal lettore LaTeX, 14 figure e due tabelle.

La dispensa finale ha 237 pagine. Il nuovo capitolo occupa le pagine fisiche 218-237, numerate 216-235. L'indice generale contiene sette collegamenti e quello del nuovo capitolo undici. Sono verificate l'unicità delle etichette, l'esistenza delle figure e la validità dei riferimenti.

I 14 controlli numerici in `verifica_numerica_Autoencoder_11-11.json` sono tutti PASS. Verificano conteggio binario, MSE, soluzione costante sulla media, norma L1, loss sparse, corruzione e ricostruzione denoising, Jacobiano e loss contractive. I due passaggi XeLaTeX finali sono riusciti. Gli avvisi registrati riguardano soltanto righe anteriori al nuovo capitolo. Non risultano errori, glifi mancanti, riferimenti irrisolti o nuovi sforamenti.

Tutte le 20 pagine nuove sono state renderizzate e controllate visivamente, con ispezioni di dettaglio delle formule, delle tabelle, della copertina e dell'indice. I ritagli delle figure sono stati rivisti per conservare etichette, assi e diagrammi. Due titoli inizialmente isolati a fondo pagina sono stati ricollocati con la relativa spiegazione. Le aree di testo e immagini del nuovo capitolo sono state controllate rispetto ai margini.

Il PDF precedente aveva 24 annotazioni personali, incluse 21 note FreeText e tre evidenziazioni, con tre popup associati. Sono conservate nel PDF aggiornato con le loro proprietà e appearance. Le pagine di contenuto preesistenti, fisiche 3-217, hanno resa identica nel confronto raster a scala 0,65. Le 12 pagine annotate sono state confrontate anche a scala 1,5 e hanno resa identica. La copertina e l'indice sono stati aggiornati. Una copia completa del PDF e del sorgente precedenti è conservata in `_archivio/Dispensa_prima_Autoencoders_2026-11-11/`.

Le impronte delle fonti, la mappa dei contenuti e i controlli sono in `fonti_Autoencoder_11-11.json`, `controllo_Autoencoder_11-11.json` e `compilazione_Autoencoder_11-11.json`. I rapporti precedenti restano verifiche storiche delle lezioni e delle conversioni alle quali si riferiscono.
