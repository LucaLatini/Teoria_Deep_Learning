---
tipo: istruzioni
formato_destinazione: LaTeX e PDF
aggiornato: 2026-12-03
tags: [istruzioni, deep-learning, latex, dispensa]
---

# Istruzioni per la dispensa di Deep Learning (`Dispensa_Deep_Learning.tex`)

Questo è l’unico documento di riferimento per scrivere, aggiornare e revisionare i capitoli teorici in `Dispensa_Teoria/Dispensa_Deep_Learning.tex`. *(Per eventuali note Markdown / laboratori in `02_Laboratorio/` resta valido `00_Istruzioni_Appunti.md`.)*

## 1. Fonti e perimetro

- **Mappa e fonti autorizzate:** consultare `00_Indice_Corso.md`, le slide in `03_Fonti/Slide/` e le trascrizioni in `03_Fonti/Trascrizioni/`.
- **Esclusioni:** restano fuori i materiali di laboratorio (`03_Fonti/Slide/LAB/`, `pytorch_slides.pdf`, `02-10.txt`, `2026-09-25_Lab_PyTorch.txt`), il modulo introduttivo (`logreg.pdf`, `machine learning.pdf`) e `Manuale_Studio_Machine_Learning_to_Deep_Learning.md`, salvo richiesta esplicita.
- **Gerarchia:** **trascrizione del docente > slide PDF > testo esistente**.
  - **Slide = scheletro:** dettano ordine degli argomenti, titoli (con numero slide e pagina PDF se differiscono), figure, grafici e formule. Integrare anche i contenuti presenti solo nelle slide se rientrano nel programma d’esame, segnalandoli localmente dove opportuno.
  - **Trascrizione = sostanza:** fornisce i perché, i passaggi sottintesi, le risposte alle domande d’aula, le analogie concrete e gli esempi orali.
- **Lettura integrale:** non dichiarare verificato ciò che non è stato letto per intero (slide inclusi diagrammi/annotazioni e tutta la trascrizione inclusi recap). Attenzione ai termini storpiati dall’audio ASR: ricostruirli solo se il contesto è univoco, altrimenti segnalare il dubbio nel rapporto separato.

## 2. Fedeltà alle fonti e regola `[Fuori slide]`

- **Solo slide + trascrizioni nel testo principale:** usare esclusivamente definizioni, formule, simboli, passaggi ed esempi presenti nelle slide o spiegati a lezione.
- **Divieti tassativi:** non aggiungere (nemmeno nei riquadri) derivazioni matematiche multi-riga esterne, esempi numerici fittizi inventati dal redattore, nuovi simboli/parametri assenti dalle fonti, teoremi collaterali o filler enciclopedico.
- **chiarimenti ammessi:** solo quando indispensabili per collegare un passaggio implicito o segnalare una convenzione, in un riquadro `\begin{quote}...\end{quote}` con prefisso fisso in grassetto:
  - `\textbf{[Fuori slide — Chiarimento]}`
  - `\textbf{[Fuori slide — Nota di notazione]}`
- **Notazione e possibili errori delle fonti:** conservare simboli e pedici delle slide (es. `g_{\mathrm{DEC}}(z;\theta)`, `\widetilde{x}`), segnalando eventuali uniformazioni fra slide diverse. Se una slide o la trascrizione contiene un errore/imprecisione, lasciarne riconoscibile il riferimento e affiancare una breve nota locale (`Nota sulla/sulle slide`).

## 3. Struttura, stile e formule

- **Un argomento principale = un `\chapter`:** aprire ogni nuovo argomento su una nuova pagina con un breve elenco navigabile dei propri sottoargomenti. L’indice generale resta limitato ai capitoli principali.
- **Cosa evitare nella struttura:** non ripetere frontmatter/agende iniziali, non creare sezioni finali autonome di riepilogo/errata e non aggiungere domande di ripasso, quiz, esercizi o flashcard (eventuali domande d’aula utili vanno integrate in forma espositiva nel punto pertinente).
- **Prosa continua e tono pragmatico:** scrivere in italiano limpido e diretto come in un manuale per lo studio d’esame; fondere spiegazione orale, analogie d’aula e slide senza formule attributive (*«il prof dice»*, *«come visto a lezione»*) e senza accorciare spiegazioni valide o ripetizioni utili.
- **Formule passo passo (quando presenti nelle fonti):**
  1. Formula evidenziata (`\boxed{...}` per i risultati chiave) con significato e dimensioni dei tensori ricavabili dai materiali.
  2. Derivazione completa riga per riga (`aligned`) dichiarando ogni passaggio, **solo** se svolta nelle slide o a lezione.
  3. Intuizione in parole + eventuali calcoli/esempi numerici **solo** se presenti nelle fonti.
  4. Rinvii interni coerenti tramite `\label` / `\ref` / `\hyperref`. Preferire spezzare formule lunghe su più righe anziché rimpicciolirle troppo.
- **Figure e tabelle:** verificare l’esistenza dei file in `Dispensa_Teoria/figure/`, usare la slide intera se contiene annotazioni manoscritte (altrimenti il ritaglio leggibile); impaginare tabelle senza tagli o celle troncate.

## 4. Regole tecniche, PDF annotato e verifiche

- **Continuità del sorgente:** lavorare direttamente sull’unico file `Dispensa_Teoria/Dispensa_Deep_Learning.tex`, senza alterarne preambolo, font, margini o stile. **Non eseguire** gli script legacy in `Dispensa_Teoria/strumenti/` (`compila.py`, `converti.py`, `revisiona_finali.py`), che sovrascriverebbero il `.tex` partendo dai vecchi frammenti.
- **Backup e protezione delle annotazioni PDF:** prima di modificare il `.tex`, salvare sempre una copia in `_archivio/`. `Dispensa_Teoria/Dispensa_Deep_Learning.pdf` contiene annotazioni personali dell’utente (**49** nei capitoli 6–8): **non sovrascriverlo** con una compilazione XeLaTeX senza preservare/re-importare le annotazioni (usare un PDF temporaneo separato per le verifiche intermedie o migrare le annotazioni con PyMuPDF dall’originale).
- **Checklist di consegna:**
  - Copertura completa di slide e trascrizioni (con controllo visivo di formule/diagrammi nei PDF o PNG) e nessun esempio/calcolo esterno inventato.
  - Doppia compilazione `xelatex -interaction=nonstopmode -halt-on-error` con `0` errori fatali, `0` `Overfull`, `0` warning non risolti, `0` caratteri mancanti e `0` `??`; verifica visiva delle pagine modificate o aggiunte.
  - Aggiornamento di `00_Indice_Corso.md` e registrazione sintetica di fonti, esclusioni e controlli in `Dispensa_Teoria/verifica/`.
