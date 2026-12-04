# Lezione del 4 dicembre 2026: Federated Learning

## Fonti
- Slide: `03_Fonti/Slide/15 Federated Learning.pdf`, pagine PDF 1–59 (slide stampate 1–52). Le pagine 57–59 sono References e Acknowledgments. Le slide 9, 13 e 15 sono costruzioni progressive (pp. 9–14, 18–19, 21–22): l'ultima pagina di ciascun gruppo contiene tutto il testo.
- Trascrizione: `03_Fonti/Trascrizioni/4-12.txt` (1013 righe, 23 blocchi T001–T023, integrità verificata). Nell'incarico il file era indicato come `04-12.txt`: il nome reale è `4-12.txt` ed è l'unico file della lezione.
- Nessuna fonte esterna. Nessuna annotazione personale nelle slide (0 rilevate).
- Esclusi: materiali di laboratorio, modulo introduttivo, `Manuale_Studio_...` (come da istruzioni).

## Letture
- Lette integralmente tutte le 59 pagine di testo estratto e i 22 PNG segnalati (pp. 4, 6, 7, 14, 20, 26, 28–29, 33–37, 39–40, 42–46, 50–51) più la p. 27 (figura della Fisher), controllando formule, indici e figure sull'immagine.
- Letti integralmente T001–T023, compresi domande d'aula e recap finale.
- Pagine senza blocchi nella mappa automatica (1, 3, 10–11, 13, 17, 24–25, 38, 42–44, 48, 54, 56–59): divisori, elenchi e slide di sintesi, trattate dal testo delle slide; le conclusioni a voce (T023) corrispondono alle slide 48–49.

## Collocazione (trascrizione → capitolo 20)
| Blocchi | Slide | Sezione |
|---|---|---|
| T001 | 6–8 | 20.1–20.3: formulazione client/server, cross-device e cross-silo |
| T002 | 9 | 20.4: pipeline, checkpoint, budget di epoche, round di comunicazione |
| T003–T004 | 10–11, 13–14 | 20.5: sfide (non-IID e joint training, partecipazione parziale, overhead, attacchi di ricostruzione e membership inference); inizio di 20.6 |
| T004–T006 | 13–16 | 20.6–20.7: FedAvg, pesi n_i, punti di forza, limite non-IID, esempio delle orecchie, tre famiglie |
| T006–T008 | 17–20 | 20.8.1: Fisher, curvatura, sensibilità, diagonale e blocchi |
| T008–T010 | 21–25 | 20.8.2–20.8.3: posterior gaussiano, λ_i, forma chiusa, uso pratico, punti di forza e debolezze (bf16, 8 e 4 bit) |
| T011–T012 | 26–30 | 20.8.4: derivazione in cinque passaggi, caso diagonale, riduzione a FedAvg |
| T013 | 32–34 | 20.9.1–20.9.2: client drift e traiettoria ideale |
| T014–T016 | 35–39 | 20.9.3–20.9.4: SCAFFOLD, c e c_i, algoritmo |
| T016–T017 | 40 | 20.9.5: bilancio, model merging, ortogonalità con Fisher, domanda sulla convergenza |
| T018–T020 | 42–44 | 20.10.1–20.10.2: prototipi, FedProto, regolarizzazione sulle feature |
| T020–T021 | 44 | 20.10.3: nearest mean classifier |
| T021–T022 | 45–46 | 20.10.4: efficienza, FL personalizzato, modelli eterogenei |
| T023 | 47–52 | 20.11: sintesi, ambienti veicolari, famiglie di metodi |

Saluti e pause finali di T023 (righe 1057–1062) restano fuori dal testo. Fuori dal testo anche l'osservazione organizzativa di T013 sulla pausa e gli aneddoti personali non tecnici.

## Note sulle slide inserite nel capitolo
- Slide 19: l'etichetta «gradients of the loss function» sotto ∇ log p è letta come gradiente della log-verosimiglianza, come nella trascrizione.
- Slide 21 e 26: «K posterior» invece di M, «F_i =∈» e λ_i nel prodotto ma coefficiente del logaritmo nella somma.
- Slide 27: il fattore C_i scritto davanti al logaritmo; conta solo che non dipenda da θ.
- Slide 38–39: c definito come somma, ma aggiornato con 1/N; w e w_i usati in modo diverso nelle slide 35–39.
- Slide 44: penalità scritta sul prototipo del client; a voce applicata alle feature dei campioni; criterio argmin della distanza nella slide e similarità massima a voce.

Nessun riquadro `[Fuori slide]` inserito.

## Termini ASR e punti dubbi
- «scuffle/scaffold» → SCAFFOLD; «fissure», «Fischer» → Fisher; «Fisher-Wader» → Fisher-weighted; «AgInFace» → Hugging Face; «IAD/IAV» → IID; «growth form» → closed form; «Berman» → Bellman (non usato nel testo); «those colors» (T009) → i λ_i; «100 medium parameters» (T007) → circa cento milioni (coerente con «80–100 milioni» di T022).
- T019 usa «concepts» come sinonimo di prototipi: nel testo si usa sempre «prototipi».
- T017, righe 779–795: alcune frasi sono troppo corrotte dall'ASR («If we close the fork, we can even exclude it», «I don't see excluding in the true optimum»). Nel testo sono riportati solo i concetti univoci: regolarizzazione proporzionale al bias di ciascun client, nessuna garanzia di accuratezza con dati non-IID.
- I numeri «100 epoche → 90%» contro «10 000 epoche → 60–70%» di T005 sono dati dal docente come esempio indicativo («I don't know»): nel testo compaiono con l'avverbio «a titolo indicativo». Stesso per «30–40 mila citazioni» di T023.

## Controlli
- Backup: `_archivio/Dispensa_prima_lezione_04-12_federated_learning_2026-12-04` (.tex e PDF annotato, hash verificato).
- Compilazione con `safe_compile.py` (due passate, nella cache): 0 errori fatali, 0 Overfull (uno iniziale, nell'equazione di SCAFFOLD, corretto), 0 caratteri mancanti, 0 riferimenti indefiniti, 0 warning residui, 0 `??` (controllato anche sul testo del PDF finale). 332 pagine.
- `check_coverage.py`: slide 1–52 tutte citate, 4 figure esistenti (`fl_slide_06`, `fl_slide_20`, `fl_slide_32`, `fl_slide_36`), 0 riquadri problematici, 0 formule attributive.
- Controllo visivo delle pagine 312–314, 319, 322–323, 326–327, 332 (pagina PDF fisica): impaginazione, formule, figure e tabella dell'algoritmo corrette.
- Preambolo, font, margini e capitoli 1–19 non modificati.
- Annotazioni: 58 su 58 ricollocate con certezza, tutte nelle stesse pagine (nessuno spostamento: il nuovo capitolo è in coda). Controllati i PNG delle pagine 175 e 226. PDF installato (332 pagine, 58 annotazioni); backup precedente in `_archivio/Dispensa_prima_migrazione_annotazioni_2026-12-04_164322`.

## Pagine della dispensa
Capitolo 20 «Federated Learning»: pagine fisiche 312–332 del PDF.
