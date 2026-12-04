# Revisione della dispensa del 26 novembre 2026

La revisione riguarda i dodici capitoli di `Dispensa_Deep_Learning.tex` nella cartella di progetto. I criteri sono quelli di `00_Istruzioni_Appunti_LaTeX.md` e dello standard Markdown che richiama. I numeri di pagina in questo rapporto indicano la pagina fisica visualizzata dal lettore PDF. Nel corpo della dispensa il numero stampato è inferiore di due, per la presenza di copertina e indice.

## Riscontro per argomento

| Capitolo | Riscontro e intervento |
|---|---|
| 1. MLP | Aggiunti gli intervalli delle slide alle prime sette sezioni e alle rispettive voci dell’indice. I dodici richiami che usavano ancora la numerazione del Markdown ora puntano alle sezioni effettive. Il conteggio di 47 parametri resta svolto per esteso a pagina 21. |
| 2. CNN | Il precedente limite della registrazione lasciava fuori i benefici della Batch Normalization. Integrata la slide stampata 80, pagina 87 di `03_conv.pdf`, in § 2.17.7, pagina 109. Le righe finali di `8-10.txt` riguardano training e inferenza. Resi espliciti il flattening, il conteggio dei pesi e il passaggio del gradiente attraverso la ReLU. Ripristinata la forma di elenco nei punti in cui comparivano asterischi nel testo. |
| 3. RNN | La conclusione sulla memoria distingue lo stato della LSTM da quello della GRU e collega la ricorrenza all’attenzione. Le indicazioni su bibliografia, ringraziamenti e laboratorio sono state tolte dal paragrafo da studiare. Conservato il riferimento ai concetti dei capitoli precedenti. |
| 4. TCN | La convoluzione causale, la dilatazione, il campo recettivo e il confronto con la ricorrenza formano un capitolo autonomo. Il testo e il suo indice corrispondono alla versione di partenza. |
| 5. Transformer | La sezione 5.12 ora tratta le slide stampate 33–41, pagine 42–60 di `Transformer.pdf`. Le righe 986–997 di `20-10.txt` chiudono con la KV cache e rinviano il seguito. MSE, MAE, discretizzazione del bersaglio, quantili e loss asimmetrica provengono dalle slide. I piccoli esempi numerici svolgono i calcoli a partire dalle formule. A pagina 177 la precisazione sulla slide 40 distingue l’identico minimo dal fattore moltiplicativo nella loss. |
| 6. GNN | Conservati il ripasso integrato nelle sezioni pertinenti e il suo collegamento alle applicazioni. Nel passaggio dedicato a GATv2 è stata rimossa una frase di lavorazione. La provenienza dei due passaggi già segnalati è precisata sotto. |
| 7. Autoencoder | Corretti un refuso e la frase sul criterio di anomalia. Il passaggio dalla ricostruzione alla generazione ora rimanda alle sezioni già presenti sui VAE, l’inferenza variazionale e la KL. |
| 8. VAE | Il § 8.8.3, pagina 249, spiega che cosa si confronta in ciascuna KL prima di leggere la formula. Lo scarto tra log-marginale ed ELBO usa il posterior esatto. La regolarizzazione nell’ELBO usa il prior. Conservati identità, dimostrazione ed esempio numerico. |
| 9. GAN | Accanto alla slide 47 il testo spiega che le transizioni illustrate dipendono dal generatore addestrato. Rimossa la digressione su come la figura era stata trattata nella trascrizione. |
| 10. VQ-VAE | Il ripasso del 24/11 è distribuito nei §§ 10.3–10.4 e 10.9. Ricontrollate le tre distanze al quadrato nell’esempio di scelta del codice. |
| 11. PixelCNN | Il capitolo separa generazione sequenziale e addestramento. L’esempio con tre probabilità condizionate dà una probabilità congiunta di 0,05 e una loss totale di circa 2,996. |
| 12. Gumbel-Softmax | Il materiale successivo alla spiegazione registrata è presente nel suo capitolo. Ricontrollate le probabilità dell’esempio con temperatura 0,5 e la nota locale sulle approssimazioni della slide 60. |

Nei capitoli CNN e Transformer, i richiami alle slide seguono il contatore stampato. Gli intervalli dei titoli principali riportano anche le pagine fisiche quando differiscono per la presenza di animazioni. I nomi delle immagini originarie sono conservati.

## Due passaggi sulle GNN

- **Aggiornamento dei nodi, § 6.4, pagina 184.** La slide 17 mostra il passaggio di messaggi. In `30-10.txt`, righe 29–36, il docente identifica gli embedding in ingresso come quelli dello strato precedente. L’osservazione sull’ordine di aggiornamento esplicita una conseguenza di questa regola ed era già presente in `originali/06_GNN.md`. L’MLP per classificare i nodi è menzionato in `29-10.txt`, righe 151–155 e 216. Il pooling sull’intero grafo è ripreso nella spiegazione del 30/10.
- **Ordine dei prodotti, § 6.7, pagina 190.** La slide 22 espone aggregazione, proiezione e attivazione. Il Markdown originale, righe 230–234, ricava dall’associatività l’uguaglianza fra i due modi di raggruppare i prodotti e osserva che il costo può dipendere dalle dimensioni. Sono una spiegazione matematica già presente negli appunti di partenza. Nelle due trascrizioni non è stata individuata una formulazione esplicita del confronto di costo.

## Verifiche e limiti

Il controllo strutturale ha riguardato tutti i 12 capitoli, le 144 sezioni, le 344 etichette e i 230 richiami interni espliciti del testo. Ogni voce dell’indice locale corrisponde, nell’ordine, alla sezione che apre. Restano tutte le 190 immagini richiamate dalla versione precedente. La sola nuova figura proviene dalla slide 37 di `Transformer.pdf`. Il controllo dei titoli non ha trovato capitoli finali di quiz, errata o riepilogo.

XeLaTeX ha prodotto un PDF di 292 pagine. Nell’ultima compilazione non risultano riferimenti irrisolti, caratteri mancanti o segnalazioni di contenuto oltre i margini. Sono state renderizzate tutte le pagine e ispezionate visivamente pagine selezionate con formule, una tabella, il nuovo grafico e annotazioni. Le 42 annotazioni su 22 pagine sono state trasferite e confrontate con l’originale per testo, tipo, posizione e aspetto. Dopo lo spostamento di una pagina, il confronto visivo dell’intera area sopra il piè di pagina risulta identico su tutte e 22.

Il confronto puntuale con slide e trascrizioni ha riguardato le lacune individuate e i passaggi indicati in questo rapporto. I registri delle conversioni e delle singole lezioni restano disponibili nella stessa cartella. La revisione non costituisce una nuova verifica frase per frase di tutte le registrazioni.
