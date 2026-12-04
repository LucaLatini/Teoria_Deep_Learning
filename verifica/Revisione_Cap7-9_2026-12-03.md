---
tipo: verifica
data: 2026-12-03
capitoli: [7 Autoencoder, 8 VAE, 9 GAN]
backup: _archivio/Dispensa_prima_revisione_cap7-9_2026-12-03/
---

# Revisione dei capitoli 7–9 rispetto a slide e trascrizioni (3 dicembre 2026)

## Fonti lette per intero
- `Autoencoders.pdf`, pagine 1–37: testo e annotazione personale di p. 20 (figura annotata già presente nel capitolo).
- `08 VAE  GAN.pdf`, pagine PDF 1–59 (slide stampate 1–53): testo e annotazioni di p. 33. PNG controllati: p. 33 (σ² nel diagramma della riparametrizzazione) e p. 45 (errore della slide 39 sul gradiente).
- `11-11.txt` (T001–T015), `12-11.txt` (T001–T020) e `17-11.txt` (T001–T020), letti per intero, compresi recap e domande d'aula.
- Restano esclusi i file di laboratorio e il modulo introduttivo.

## Esito per capitolo

### Capitolo 7 — Autoencoder
- **Nota sulla slide 17 ridotta:** è stata tolta la derivazione esterna con la riscalatura `h'=c h`, `g'(h')=g(h'/c)` e `c²`. Resta il contenuto della slide: stesso sottospazio della PCA, ma non la stessa base.
- **Contenuti orali reintegrati:**
  - autoencoder come primo tentativo di apprendimento non supervisionato con reti neurali, tramite la compressione;
  - il DAE come apprendimento *implicito* del manifold, con un campo di vettori invece della curva;
  - il CAE che ripulisce in parte i dati, perché il rumore è fra le piccole perturbazioni;
  - annuncio del VAE: metodo generativo che stacca l'encoder e campiona il codice; teoria variazionale come limite inferiore trattabile.
- Due riquadri `[Fuori slide — Chiarimento]` avevano il titolo dentro il grassetto del prefisso: uniformati.

### Capitolo 8 — VAE
- **Calcolo esterno rimosso:** nella nota sull'esempio orale della riparametrizzazione è stato tolto il calcolo con `√3` (4,866025). Resta la precisazione che il fattore 3 è una deviazione standard, con varianza 9.
- **Contenuto orale reintegrato:** i modelli di diffusione ottimizzano l'ELBO come il VAE; il progresso recente è una scalatura della stessa idea (17/11, T011).

### Capitolo 9 — GAN
- **Contenuti orali reintegrati:**
  - training «a mess»: equilibrio difficile, accorgimenti euristici, più attenzione al discriminatore;
  - le GAN come inizio della generazione di immagini su larga scala, pur arrivando dopo i VAE;
  - confronto stabilità/realismo fra VAE e GAN.
- **Frase che contraddiceva la trascrizione:** sulla diffusione «non semplicemente lo stesso modello con più strati». È stata sostituita con la versione orale: la diffusione è stabile, dà buoni campioni ed è lo stato dell'arte.
- **Notazione:** aggiunta una `[Fuori slide — Nota di notazione]`. La slide 41 usa `m` per il minibatch; il testo usa `B` perché `m` indica la dimensione latente.

## Lasciato invariato (scelta esplicita)
- I riquadri «Precisazione / Nota sulla slide» con titolo, nello stesso stile già accettato nei capitoli 3–6. Fra questi le note correttive su:
  - slide 39 (`D(G(z))→0`, verificata sul PNG);
  - slide 27–28 (`σ²` invece di `σ` nel disegno);
  - convenzione orale delle etichette reale/falso;
  - ELBO che «svanisce» nella conclusione orale;
  - derivata L1 e media nel denoising (riquadri `[Fuori slide]`).
- L'esempio orale della riparametrizzazione (media 4, fattore 3, ε = 0,5 → 5,5) resta: proviene dalla lezione. Resta anche il conto 512×512 = 262.144, prodotto immediato del dato orale.
- Le forme dei tensori (`B×m`, `B×d`, `B×1`), i learning rate `η_D`, `η_G` e la stima KL tramite campioni: dimensioni ricavabili o spiegazioni orali.
- La derivazione dell'ELBO passo per passo, svolta a lezione e nelle slide 15–17.

## Controlli
- Doppia compilazione XeLaTeX su PDF temporaneo: 0 errori fatali, 0 Overfull, 0 caratteri mancanti, 0 riferimenti indefiniti, 0 `??`; 311 pagine. Le pagine modificate sono state controllate visivamente.
- `check_coverage`: tutte le figure presenti, nessuna formula attributiva, riquadri `[Fuori slide]` conformi dopo la correzione. Le slide non citate (titoli, agenda, divisori, ringraziamenti) non hanno contenuto didattico.
- Simulazione della migrazione delle annotazioni: 57 su 58 ricollocate con certezza e 1 da verificare (evidenziazione a p. 215), controllata sul PNG: è sulla frase corretta. Dopo la conferma dell'utente il PDF è stato installato. Il PDF precedente è in `_archivio/Dispensa_prima_migrazione_annotazioni_2026-12-03_191720/`. Il PDF installato ha 311 pagine e contiene tutte le 58 annotazioni: 45 note, 7 evidenziazioni e 6 tratti a mano.
