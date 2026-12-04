# Verifica della lezione VAE e GAN del 17 novembre 2026

La dispensa corrente conta **271 pagine**. Il capitolo 8 sui VAE occupa le pagine fisiche 238-258; il capitolo 9 sulle GAN comincia a pagina fisica 259. La nuova lezione amplia direttamente il sorgente unico `.tex`, mantenendo capitoli distinti per i due argomenti.

## Fonti e copertura

Sono state lette integralmente `03_Fonti/Trascrizioni/17-11.txt` (50.075 caratteri decodificati, intervalli contigui 0-18.000, 18.000-36.000 e 36.000-50.075), le 60 pagine di `03_Fonti/Slide/08 VAE  GAN.pdf` e il capitolo VAE precedente. Le slide sono state anche renderizzate e ispezionate, comprese le annotazioni sulla pagina fisica 33. Le impronte sono in `fonti_VAE_GAN_17-11.json`; le fonti originali non sono modificate.

Il ripasso viene integrato nelle sezioni esistenti, senza creare un capitolo per data o ripetere l'intera esposizione precedente:

| Destinazione | Integrazione |
|---|---|
| 8.5 | Significato della scelta variazionale entro una famiglia parametrica. |
| 8.6 | Calcolo della KL come media di differenze di logaritmi, campionamento dalla prima distribuzione e limiti della stima. |
| 8.11 | Trattabilità delle gaussiane, parametri, campionamento, likelihood e KL; analogia con l'inizializzazione dei pesi. |
| 8.13-8.14 | Prior fissato e posterior dipendente dall'ingresso; compromesso con la ricostruzione e ragione del campionamento generativo dal prior. |

La prosecuzione VAE sviluppa riparametrizzazione, derivate e campioni, **slide stampate 27-30, pagine fisiche 33-36**. Le GAN seguono le **slide stampate 32-53, pagine fisiche 38-59**: ruoli delle reti, analogia dei falsari, aspettative e minimax, aggiornamenti alternati, gradienti, obiettivo non saturante, algoritmo, campioni e vicini, DCGAN, aritmetica latente, vincoli semantici, traduzione fra domini e limiti. Il cenno finale alla diffusione resta un raccordo, senza introdurne l'addestramento.

Interpolazione DCGAN, dettagli delle varianti Wasserstein/LSGAN e Progressive GAN/StyleGAN sono distinti come contenuti delle slide privi di sviluppo tecnico nella trascrizione. Agenda, divisori e ringraziamenti non diventano pagine autonome degli appunti; la griglia di cifre della slide 42 è rappresentata dalla versione con vicini della slide 43. Ripetizioni verbali e domande sono fuse con le spiegazioni pertinenti. Non sono aggiunti quiz, domande di ripasso, riepiloghi o errata finali autonomi.

## Refusi e precisazioni

Le ricostruzioni terminologiche sono fondate su contesto e formule: generative al posto di genetic, latent al posto di Latin, anomaly detection al posto di anonymous detection, ELBO al posto delle varianti fonetiche elbow/angle, KL e Gaussian nei rispettivi contesti, VGG e ResNet nel richiamo alle reti preaddestrate. Frammenti fonetici irrecuperabili e nomi non univoci non sono trasformati in informazioni inventate.

Le precisazioni sostanziali restano locali nel testo, con formulazione delle fonti riconoscibile:

- Il fattore della riparametrizzazione è la deviazione standard: il disegno delle slide 27-29 scrive erroneamente σ², mentre il punto testuale della slide 28 usa σ. L'esempio orale 4 + 3·0,5 = 5,5 usa 3 come deviazione standard; se 3 fosse la varianza occorrerebbe la radice.
- La riparametrizzazione preserva la distribuzione dei campioni. Il rumore è indipendente dai parametri dell'encoder e non coincide con il codice del posterior prima della trasformazione.
- La convenzione iniziale delle etichette GAN viene esplicitamente ricondotta a quella delle formule: reale=1, falso=0. Il discriminatore restituisce una probabilità di classe.
- La slide 39 e il corrispondente passaggio orale invertono il valore problematico di D(G(z)): il falso riconosciuto con sicurezza ha uscita vicina a zero. Il limite del logaritmo e la derivata della composizione con la sigmoide sono esplicitati.
- Le loss originaria e non saturante del generatore hanno lo stesso intento, ma gradienti differenti; il loro rapporto non è un'identità algebrica.
- Il richiamo al posterior collapse non viene usato per diagnosticare il collasso dal solo aspetto sfocato. Un vicino visivo non prova da solo memorizzazione. «Loss learned» e «No evaluation metric» sono contestualizzati senza trasformarli in affermazioni assolute.

Gli esempi supplementari rendono verificabili i passaggi delle fonti e sono identificati come illustrativi. Non sono aggiunte derivazioni sulle varianti soltanto richiamate, né fonti web.

## Verifiche

I **27 controlli numerici sono tutti PASS**, compresi arrotondamenti, riparametrizzazione scalare e vettoriale, segni del gioco GAN e derivate controllate anche mediante differenze finite. Il file dedicato è `verifica_numerica_VAE_GAN_17-11.json`.

Il controllo strutturato dei capitoli VAE e GAN rileva 389 espressioni matematiche, tre tabelle e 16 figure, di cui 11 nuove. Tutte le 217 espressioni matematiche VAE precedenti sono conservate; tutti i 140 blocchi del corpo VAE precedente sono riscontrati nel nuovo sorgente. Le 9.504 occorrenze di parole della prosa risultano nel PDF, dopo normalizzazione e ricomposizione delle sillabazioni. Etichette, riferimenti e asset sono validi.

Due passaggi finali XeLaTeX sono riusciti. Gli avvisi restano nei capitoli preesistenti: nessun nuovo overfull, carattere mancante o riferimento irrisolto riguarda VAE e GAN. La copertina, l'indice e tutte le pagine dei due capitoli sono state renderizzate e ispezionate; due titoli isolati sono stati corretti prima della verifica finale. Le figure mantengono le parti visibili, le etichette e le annotazioni pertinenti delle slide.

## Conservazione e salvataggio

Il corpo dei primi sette capitoli è identico byte per byte nel `.tex`. Le pagine fisiche 3-237 sono identiche nel confronto dei render a scala 0,65; le pagine annotate di quella parte sono identiche anche a scala 1,5. Sono conservate **tutte le 36 annotazioni personali** presenti all'inizio del lavoro, con controllo del contenuto e della posizione. Le due note VAE sono associate ai rispettivi passaggi; nella nuova impaginazione i loro ancoraggi e rettangoli restano invariati.

Il backup iniziale è `_archivio/Dispensa_prima_Lezione_2026-11-17/`, nella radice del progetto. Il riscontro completo è in `controllo_VAE_GAN_17-11.json`; fonte, figure e compilazione hanno i JSON dedicati. Il PDF principale viene sostituito soltanto dopo questi controlli, verificando che la copia precedente non sia stata modificata durante il lavoro.
