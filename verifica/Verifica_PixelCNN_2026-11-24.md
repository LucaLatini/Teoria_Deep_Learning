# Verifica della stesura del 24 novembre 2026

Sono stati letti `03_Fonti/Trascrizioni/24-11.txt` e il PDF `03_Fonti/Slide/09 Discrete AI VQVAE and PixelCNN.pdf`. I titoli della dispensa usano la numerazione stampata delle slide. Le pagine fisiche della tabella comprendono anche gli stati intermedi delle animazioni.

## Collocazione dei contenuti

| Fonte | Contenuto | Collocazione |
|---|---|---|
| Trascrizione, righe 1–57 e 141–151. Slide 14–22, pagine PDF 16–26. | Due vettori del posterior gaussiano, proposta continua del VQ-VAE, griglia 3×3 di indici, recupero dei vettori, codebook appreso e analogia con i token visivi. | Capitolo 10, sezioni 10.3–10.4. |
| Trascrizione, righe 58–140. Slide 31–33, pagine PDF 35–39. | Campionamento dal prior del VAE, confronto con il VQ-VAE, tentativi di generazione per modifica o estrazione indipendente, dipendenze spaziali e prior appreso. | Capitolo 10, sezioni 10.3 e 10.9. |
| Trascrizione, righe 152–345. Slide 34–40, pagine PDF 40–47. | Dataset di griglie, regola della catena con tre codici, ordine delle variabili, generazione di testo token per token e distribuzioni categoriali sui codici. | Capitolo 11, sezioni 11.1–11.2. |
| Trascrizione, righe 346–439 e 696–699. Slide 41–44, pagine PDF 48–62. | Ordine raster, pesi condivisi, griglia 3×3, nove passate, limiti della generazione sequenziale e decodifica. | Sezione 11.3. |
| Trascrizione, righe 560–622 e 681–690. Slide 45–46, pagine PDF 63–64. | Accesso al solo contesto precedente, mascheramento dei kernel e analogia con il Transformer. Maschere A e B descritte nelle slide. | Sezione 11.4. |
| Trascrizione, righe 440–559, 623–680 e 691–695. Slide 47–49, pagine PDF 65–67. | Teacher forcing, forma dei logits, target one-hot, cross-entropy per cella, aggregazione e pseudocodice. Il flusso complessivo è distribuito fra le sezioni 11.1, 11.3 e 11.5. | Sezione 11.5. |
| Slide 50, pagina PDF 68. | Gated PixelCNN, gate e figura. | Sezione 11.6. |
| Trascrizione, righe 700–758. Slide 51–54, pagine PDF 69–73. | Log-likelihood esatta del dato modellato, soglie e anomalie, lavoro di Abati et al. e applicazioni oltre il prior del VQ-VAE. | Sezione 11.7. |
| Slide 55–65, pagine PDF 74–84. | Scelta hard, STE, Gumbel-Softmax e riparametrizzazione, temperatura, esempi PyTorch e selezione di moduli. Il blocco deriva dal PDF. | Capitolo 12. |

Le animazioni della slide 43 sono rappresentate con la griglia iniziale, quella dopo due estrazioni e la griglia completa. Il testo esplicita la regola che vale anche per i fotogrammi intermedi. Le slide 53–54 sono state integrate nei paragrafi pertinenti, compreso il flusso VQ-VAE e PixelCNN. Le slide 56–58 riprendono il codice, il messaggio di errore e lo STE già presenti nel capitolo 10, a cui si rimanda. Le slide 66–70 contengono riferimenti bibliografici e crediti. I riferimenti usati per spiegare figure e varianti sono richiamati nel testo.

## Refusi e precisazioni

- Il contesto permette di recuperare VAE, VQ-VAE, posterior, prior, codebook, tensore, PixelCNN, teacher forcing, ground truth, softmax, argmax, cross-entropy ed ELBO dalle rispettive forme corrotte nella trascrizione. Gli estremi inconsistenti degli indici pronunciati a titolo di esempio non determinano il valore di \(K\). L'esempio orale con 255 classi e lo schema della slide 41 con indici da 0 a 255 rimangono due casi distinti.
- Le due probabilità riprese in aula sono la probabilità congiunta della griglia e le sue probabilità condizionate. Per lo scoring la somma delle cross-entropy è la log-likelihood con segno cambiato. Nel sistema combinato con il VQ-VAE si valuta la probabilità della griglia latente. La formula della slide 51 per i pixel è riportata con il suo contesto.
- La riga di campionamento della slide 49 denomina `probs` i logits. Il codice della dispensa applica esplicitamente la softmax prima dell'estrazione. La nota alla slide 58 distingue l'indice del minimo dal vettore del codebook letto all'indice.
- Le note accanto alle slide 59–61 distinguono logits e logaritmi dei pesi positivi e riportano i valori originali della slide 60 insieme al ricalcolo. I campioni delle slide 63–64 dipendono dal rumore estratto. Il commento della slide 64 sul valore da incoraggiare è chiarito rispetto alla minimizzazione del quadrato.

## Controlli sul PDF e sul sorgente

Due passate XeLaTeX, senza riferimenti irrisolti o caratteri mancanti. Il PDF contiene 291 pagine. Il capitolo 10 inizia a pagina fisica 272, il capitolo 11 a 282 e il capitolo 12 a 289. Sono state verificate le nuove pagine, le sette figure, i rimandi e gli indici.

I primi nove capitoli sono identici nel sorgente. Le pagine fisiche 3–271 sono visivamente identiche e conservano le 42 annotazioni. Sono stati verificati i calcoli della regola della catena, della cross-entropy e della softmax. Una copia del sorgente e del PDF precedenti è in `_archivio/Dispensa_prima_Lezione_2026-11-24/`.
