# Dispensa di teoria — Deep Learning

La dispensa comprende, nell’ordine, MLP, CNN, RNN, TCN, Transformer, GNN, Autoencoder, VAE, GAN, VQ-VAE, PixelCNN, Gumbel-Softmax, self-supervised learning, apprendimento contrastivo, SimCLR, Barlow Twins, reti siamesi e DINO, CLIP. Il manuale introduttivo di Machine Learning è escluso come richiesto.

- `Dispensa_Deep_Learning.pdf`: documento pronto da leggere, con indice navigabile.
- `Dispensa_Deep_Learning.tex`: unico sorgente LaTeX, contenente tutto il testo.
- `figure/`: immagini originali e diagrammi necessari alla compilazione.
- `00_Istruzioni_Appunti_LaTeX.md`: istruzioni redazionali per mantenere la coerenza con gli appunti Markdown.
- `Verifica_conversione.md`: rapporto sintetico di copertura ed esclusioni.
- `verifica/`: registro completo, impronte dei blocchi e verifiche indipendenti.
- `originali/`: copie inalterate dei cinque Markdown usati come fonte e dello standard redazionale di riferimento.
- `strumenti/`: script impiegati per conversione e controllo.

## Compilazione

Mantenere il file `.tex` e la cartella `figure/` nella stessa directory. Aprire un terminale in quella directory ed eseguire due volte:

```sh
xelatex -interaction=nonstopmode -halt-on-error Dispensa_Deep_Learning.tex
```

Il compilatore è XeLaTeX. Sono utilizzati font TeX Gyre Pagella, TeX Gyre Heros e Latin Modern, distribuiti con TeX Live. Nel proprio editor selezionare `Dispensa_Deep_Learning.tex` come documento principale. Non è necessario installare Mermaid per compilare: i diagrammi PDF sono già inclusi.

## Verifiche

Le spiegazioni non sono state sintetizzate. Restano inclusi esempi numerici, derivazioni, tabelle didattiche, immagini, diagrammi e note locali sulle fonti. Su richiesta del 30/10/2026 sono rimossi i finali autonomi di riepilogo ed errata, dopo averne riscontrato le informazioni nel corpo. Il testo delle note locali è conservato; la sola etichetta «Errata slide» diventa «Nota sulla/sulle slide». Metadati iniziali e agende ripetute sono esclusi; le convenzioni editoriali iniziali sono conservate nel rapporto. Il controllo della revisione riguarda la conservazione dei contenuti del corpo e la resa del PDF, non una nuova revisione scientifica di tutte le fonti.

Per ripetere il confronto indipendente fra contenuto strutturato e LaTeX, con Python e Pandoc installati:

```sh
python strumenti/verifica_semantica.py
```

Il rapporto tecnico conserva anche i casi in cui il lettore LaTeX di Pandoc interpreta diversamente numeri testuali o numerazioni. Le verifiche delle formule e delle parole sono registrate separatamente. Gli script di rigenerazione dei diagrammi richiedono Mermaid, Playwright e Chrome locali; i loro percorsi vanno configurati per il proprio ambiente.

## Struttura per argomento

L’indice generale contiene soltanto i dieci argomenti principali. Ogni capitolo apre su una nuova pagina e contiene il proprio elenco navigabile delle sezioni. TCN e Transformer sono capitoli separati; il corpo teorico preesistente è conservato integralmente.

La revisione dei soli finali è descritta in `verifica/Revisione_finali_2026-10-30.md`; la corrispondenza di ogni voce esclusa con il corpo è documentata in `verifica/revisione_finali_2026-10-30.json`. I blocchi precedenti sono conservati in `verifica/prima_revisione_finali/` per un confronto ripetibile.

## GNN: lezioni del 29 e 30 ottobre 2026

Il capitolo integra `06 GNN.pdf`, `29-10.txt` e `30-10.txt` fino alla slide numerata 56 inclusa, corrispondente alla pagina fisica 58 del PDF. La lezione del 30/10 riprende dalla slide 20 e sviluppa dalla slide 30 i compiti su grafi, il pooling, le ST-GCN, le GAT e GraphCast. È una redazione da fonti didattiche; i dettagli presenti soltanto nelle slide sono segnalati nel testo. La nota Markdown di lavorazione è inclusa in `originali/06_GNN.md`; il testo definitivo è incorporato nel sorgente `.tex` unico. I rapporti dedicati `verifica/Verifica_GNN_2026-10-29.md` e `verifica/Verifica_GNN_2026-10-30.md` distinguono le due stesure e documentano copertura, precisazioni e verifiche numeriche.

Lo script `revisiona_finali.py` conserva il procedimento storico della sola revisione dei finali e interrompe l’esecuzione quando rileva fonti aggiornate: non va usato per ripristinare la vecchia fotografia sopra le lezioni successive. Per ricompilare la versione corrente sono sufficienti il sorgente unico e le figure.

## Autoencoder, lezione dell'11 novembre 2026

Il capitolo 7 integra `Autoencoders.pdf` fino alla slide 36 e l'intera trascrizione `11-11.txt`. Le pagine fisiche coincidono con i numeri delle slide. Il capitolo è scritto direttamente nel sorgente unico e comprende apprendimento delle rappresentazioni, manifold, rapporto con la PCA, ricostruzione, collasso, autoencoder sparse, denoising e contractive e applicazioni al rilevamento di anomalie. Gli esempi numerici esplicativi e le precisazioni alle fonti sono riconoscibili nel testo. I VAE sono soltanto introdotti come prosecuzione.

Il rapporto `verifica/Verifica_Autoencoder_2026-11-11.md` documenta fonti, copertura e controlli. `verifica/verifica_numerica_Autoencoder_11-11.json` contiene i calcoli degli esempi. Il PDF conserva le annotazioni personali presenti prima dell'aggiornamento.

Per le prossime lezioni si prosegue sul `.tex` corrente e si compila con il comando XeLaTeX indicato sopra. Gli script storici che riassemblano i cinque Markdown e i frammenti temporanei descrivono il procedimento precedente all'aggiunta di questo capitolo. Il controllo `verifica_semantica.py` confronta quelle conversioni storiche. La nuova stesura diretta ha il proprio rapporto di verifica.

## VAE, lezione del 12 novembre 2026

Il capitolo 8 integra l’intera trascrizione `12-11.txt` e `08 VAE  GAN.pdf` fino alla slide stampata 26, corrispondente alla pagina fisica 32. La slide stampata 7 ha sette pagine di animazione. Le formule sono ricostruite nel testo e la derivazione dell’ELBO conserva tutti i passaggi. Gli esempi numerici esplicativi sono verificati e le precisazioni sulle fonti restano locali. Il rapporto `verifica/Verifica_VAE_2026-11-12.md` documenta anche i refusi della trascrizione e il perimetro della lezione. La lezione del 17 novembre riprende dalla slide 27 e completa questa parte.

La versione corrente conserva tutte le annotazioni personali presenti nel PDF prima di questo aggiornamento. Prima di una compilazione autonoma occorre conservarne una copia e riportare poi le annotazioni nel nuovo PDF. La compilazione del solo sorgente produce il testo e le figure della dispensa.

## VAE e GAN, lezione del 17 novembre 2026

Il ripasso di `17-11.txt` integra le sezioni esistenti su scelta gaussiana, KL, prior e generazione. Il capitolo 8 prosegue con riparametrizzazione e campioni, fino alla slide stampata 30, pagina fisica 36. Il nuovo capitolo 9 contiene le GAN fino alla slide stampata 53, pagina fisica 59. Le parti richiamate soltanto nelle slide sono segnalate; le correzioni restano accanto ai passaggi pertinenti.

Il rapporto `verifica/Verifica_VAE_GAN_2026-11-17.md` documenta copertura, refusi e controlli. Le 36 annotazioni personali presenti all’inizio dell’aggiornamento sono conservate; le due note del capitolo VAE seguono i relativi passaggi dopo la nuova impaginazione.

## VQ-VAE, lezione del 19 novembre 2026

Il capitolo 10 integra `19-11.txt` e `09 Discrete AI VQVAE and PixelCNN.pdf` fino alla slide stampata 33, pagina fisica 39. Il testo tratta rappresentazioni discrete, quantizzazione vettoriale, STE, training, compressione e introduzione al prior appreso. La trattazione di PixelCNN comincia dalla slide 34. Il rapporto della lezione è `verifica/Verifica_VQVAE_2026-11-19.md`.

## PixelCNN e Gumbel-Softmax, aggiornamento del 24 novembre 2026

Il ripasso di `24-11.txt` integra il capitolo 10 nei passaggi su posterior gaussiano, griglia di indici e prior appreso. Il capitolo 11 usa la trascrizione e le slide stampate 34–54. Il capitolo 12 tratta le slide 55–65, dedicate a Gumbel-Softmax. Il rapporto `verifica/Verifica_PixelCNN_2026-11-24.md` documenta la copertura e le verifiche.
