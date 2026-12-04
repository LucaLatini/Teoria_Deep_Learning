# Pulizia delle aggiunte fuori fonte · 29 novembre 2026

| Capitolo e pagine fisiche | Intervento |
|---|---|
| 1 MLP - Multilayer Perceptron · 3–40 | Ripristinata la formula della slide 32 per l’approssimazione universale. Rimossi tabella L1/L2 con pesi scelti, loss costruite riusando gli score, backpropagation scalare, fan-in e dropout. Conservati i calcoli originali delle slide 15 e 18. |
| 2 CNN - Reti neurali convoluzionali · 41–103 | BatchNorm su due mappe, calcoli con attivazioni e residui assegnati e derivate aggiuntive. Ripristinati media, varianza, normalizzazione e trasformazione affine della slide 77. |
| 3 RNN - Reti neurali ricorrenti · 104–132 | Passo ricorrente, esempio BPTT, LSTM scalare, coefficienti autoregressivi e clipping scelti dal redattore. Mantenuta la derivazione BPTT della slide 27. |
| 4 TCN - Temporal Convolutional Networks · 133–144 | Ricorrenza generale del campo recettivo e calcoli con pesi o dati fittizi. Mantenuti la frase su Asimov e i livelli della rete illustrata. |
| 5 Transformer · 145–165 | Calcoli aggiunti su LayerNorm, matrici Q/K/V, softmax, concatenazione, pooling, conteggi e quantili. Mantenute la regola di attenzione e la normalizzazione per riga. |
| 6 GNN - Graph Neural Networks · 166–201 | Cammini a due e tre nodi, conti dei filtri, associatività e costo, esempi di classificazione, pooling e aggiornamenti GAT. La regola GCN e la tabella delle forme usano i pedici dello strato di arrivo. Per la GAT si usa la proiezione indicata dalla slide. |
| 7 Autoencoder · 202–219 | Proiezione PCA ausiliaria, compressione fittizia, dimostrazione sulla media, costi numerici sparse, denoising e contractive. La figura del denoising conserva la spiegazione dello spostamento verso il dato pulito. |
| 8 VAE - Autoencoder variazionali · 220–237 | Esempi discreti di marginale, KL, ELBO e Monte Carlo, batch fittizio, stimatori ausiliari, espansione gaussiana con varianza fissa, confronto tra ricostruzioni e derivate del campionamento. Conservati il decoder e la ricostruzione della slide 24, l’identità ELBO e l’esempio orale di traslazione e scala. |
| 9 GAN - Reti generative avversarie · 238–248 | Conti sui segni del minimax, derivate attraverso il logit e tabella di confronto numerico dei gradienti. Conservato il confronto grafico fra gli obiettivi. |
| 10 VQ-VAE - Quantizzazione vettoriale · 249–257 | Punteggi arbitrari della query, scelta fra tre prototipi, confronto numerico di impegno e regolarizzazione, rapporto di compressione con profondità di colore ipotizzata. |
| 11 PixelCNN - Modelli autoregressivi · 258–264 | Probabilità ipotetiche di una sequenza, calcolo numerico delle cross-entropy e pedici ausiliari per casella. Conservate fattorizzazione e distinzione fra training e generazione. |
| 12 Gumbel-Softmax · 265–267 | Conservati i logits, il rumore, la temperatura e la nota sui valori della slide 60. Nessun riquadro pesante nella versione di partenza. |
| 13 Self-supervised learning · 268–274 | Rimossi il costo scelto per la rotazione e il conteggio ipotetico delle patch mascherate. Conservati le quattro rotazioni, le analogie e i valori del grafico. |
| 14 Apprendimento contrastivo · 275–277 | Rimossi i confronti su vettori scelti, i margini fittizi e le abbreviazioni aggiunte a contrastive loss, triplet loss e InfoNCE. Restano le formule delle slide. |
| 15 SimCLR · 278–281 | Rimossi l’esempio vettoriale sul coseno e il batch artificiale da due immagini. Conservati i confronti della lezione sul batch. |
| 16 Barlow Twins · 282–283 | Rimosso il calcolo con matrice di correlazione scelta a mano. Conservati entrambi i termini della loss. |
| 17 Reti siamesi e DINO · 284–286 | Rimossi gli aggiornamenti numerici di un peso BYOL e del centro DINO e la cross-entropy su probabilità assegnate. Ripristinati gli aggiornamenti di temperatura e centro nella notazione dello pseudocodice DINO. |
| 18 CLIP · 287–288 | Rimossi i conteggi su tre coppie e gli score inventati per la scelta della classe. Conservati l’allineamento immagine–testo e il trasferimento zero-shot. |

I 97 riquadri della precedente revisione sono stati rimossi. Nessun nuovo riquadro fuori slide. I riferimenti alle sezioni eliminate sono stati controllati nel sorgente e nel PDF. Il backup conserva la versione annotata di partenza.

Verifica con XeLaTeX dopo ciascun capitolo e doppia compilazione finale. Il PDF ha 288 pagine. Verificati rendering, collegamenti, preambolo e richiami alle figure. Le 49 annotazioni coincidono per tipo, identificativo, autore e contenuto. L’evidenziazione sul campo di correzione del denoising segue ora la frase che descrive lo spostamento senza i simboli ausiliari eliminati. La nota personale su z e a(z) rimane accanto alla spiegazione del valore atteso; il testo della nota conserva la notazione usata nella versione precedente.
