# Lezione del 3 dicembre 2026: Continual Learning

Fonti consultate integralmente: 835 righe di `03_Fonti/Trascrizioni/03-12.txt` (blocchi T001–T020: L1-56, L57-89, L90-124, L125-160, L161-210, L211-244, L245-283, L284-317, L318-364, L365-400, L401-461, L462-506, L507-550, L551-591, L592-633, L634-667, L668-710, L711-747, L748-795, L796-835, recap e domande d'aula inclusi) e 83 pagine di `03_Fonti/Slide/14 Continual Learning.pdf` (numerazione stampata = pagine PDF). Testo estratto di tutte le pagine; PNG controllati per le 40 pagine segnalate (formule, figure, annotazione) e per le pagine 4, 5, 13, 15, 25, 56. La pagina 8 è un overlay coperto dalla 9. Nessuna fonte esterna nel corpo del testo.

Nuovo capitolo: **19 Continual Learning**, inserito dopo CLIP (righe ≈12482–13060 del `.tex`), capitoli 1–18 non modificati. Backup preventivo: `_archivio/Dispensa_prima_continual_learning_03-12_2026-12-03/`.

| Trascrizione | Slide | Collocazione (Capitolo 19) |
|---|---|---|
| T001–T002 (L1–89) | 1–15 | § 19.1–19.2. Esempi umani (aritmetica, esami), Barnes & Underwood, McCloskey & Cohen, catastrophic forgetting, SGD senza memoria, figura W_A/W_B/W_{A+B}. |
| T003–T004 (L90–160) | 15–21 | § 19.2–19.4. Vincolo di accesso ai dati, joint training, CL e LLM, scenario MNIST binario, obiettivo (1), plasticità e consolidamento sinaptico. |
| T005–T007 (L161–283) | 22–29 | § 19.4–19.5. Loss di EWC, Fisher e derivata seconda, diagonale = gradiente al quadrato, esempio della fusione di modelli; benchmark, protocollo, ACC, BWT/FWT a voce. |
| T008–T010 (L284–400) | 31–41 | § 19.6–19.8. Task-IL, Class-IL (analogia «una slide sì e una no»), Domain-IL e LLM, GCL, online, semi-supervised, Data-IL; tassonomia; PNN. |
| T011–T012 (L401–506) | 41–51 | § 19.8–19.9. Limiti delle PNN, PackNet e analogia con il dropout; regolarizzazione dei pesi e della funzione, teacher–student. |
| T013–T015 (L507–633) | 52–56 | § 19.9–19.10. LwF, domanda sulla coerenza fra classi, knowledge distillation, limiti di LwF; idea del replay e analogia degli appunti. |
| T016–T018 (L634–747) | 56–67 | § 19.10–19.11. ER, loss, pseudocodice, buffer e distribuzione congiunta, reservoir sampling, altre strategie, DER/DER++, GEM. |
| T019–T020 (L748–835) | 68–80 | § 19.12. Motivazione privacy, token apprendibili, prompt per compito, pool e chiave–query di L2P, tre fasi dell'algoritmo, collegamento al prompting dei modelli conversazionali. |

## Parti solo nelle slide (segnalate nel testo con «Nota sulla/sulle slide»)

Slide 16–17 (trend e aziende), 30 (grafico VCL), 45 (PathNet, Piggyback, HAT e osservazione sulla capacità), 66 (risultati sperimentali), 69–73 (motivazioni rehearsal-free, salvo la privacy), 81–82 (bilancio di L2P e sintesi). Integrate dal solo PDF anche: slide 54 (bilancio della regolarizzazione, i cui limiti sono però discussi a voce per LwF), 62–63 (in parte commentate), 67 (MER, iCaRL, LUCIR solo elencati), 74–76 (notazione dello Shallow Prompt Tuning e strategie, solo in parte a voce). Slide 83 (ringraziamenti): esclusa, non didattica. Copertina, agenda e divisori (1–3, 26, 38, 47, 55, 68) orientano la struttura.

A voce è stato indicato che L2P non sarà chiesto in questa forma: il prompting sarà ripreso nella lezione sul transfer learning / fine-tuning efficiente nei parametri. Nel testo resta una frase neutra («vale soprattutto come riferimento»).

## Note, refusi e termini ASR

- Annotazione personale a p. 21 («fisher information metric»): letta; la slide 21 è inclusa intera con l'annotazione.
- Ricostruzioni univoche dal contesto: «computer/continue learning» = continual learning; «Patrick et al.» = Kirkpatrick; «people cheaper than mean cheap» = EWC; «Fischer» = Fisher; «subor calculus» = derivata seconda; «NIST/nest» = MNIST; «Cypher» = CIFAR; «BACnet/backnet/VATnet» = PackNet; «Linton» = Hinton; «reaction methods» = rehearsal; «was sampling» = reservoir sampling; «LLAMS» = LLM; «BIT» = ViT; «three ASA» = rehearsal-free.
- Incerti, non usati alla lettera: «learnable vitals» (reso come vettore con `requires_grad=True`), «noise distillation» (letto come distillazione), «Casan-Potidio learning», «QAM» (generalizzato in «modello a pesi aperti»). La data orale della knowledge distillation («inizio anni 2000») non è riportata; si cita solo Hinton.
- Lapsus «1929» per l'esperimento: vale il 1959 della slide 6.
- Dimensioni della Fisher per ChatGPT citate a voce in modo incerto («one trillion … or 20 millions»): il testo non riporta numeri.
- Omessi: aneddoto sul nome di DER e osservazioni sulla paternità dell'articolo; saluti finali.
- Notazione: slide 61 usa M sia per dimensione sia per contenuto del buffer (nel testo 𝓜 per il contenuto, con nota); N e M cambiano significato fra slide 74, 78 e 80 (nota); γ della slide 80 non definita (unico riquadro `[Fuori slide — Nota di notazione]`). Slide 19 usa D_t, slide 57–58 𝒟_t: conservate come nelle fonti. Due slide (13 e 14) hanno lo stesso titolo «(5)»: irrilevante, i titoli del testo usano i numeri di slide.

## Figure

19 figure in `Dispensa_Teoria/figure/cl_slide_NN.png` (07, 15, 18, 21 intera, 25, 30, 32, 33, 34, 35, 44, 46, 49, 53, 58, 64, 66, 78, 80), ritagliate a 220 dpi e controllate a vista.

## Controlli

- `safe_compile.py` (doppia passata XeLaTeX): 0 errori fatali, 0 Overfull, 0 caratteri mancanti, 0 riferimenti indefiniti, 0 `??`; 311 pagine. Gli Underfull segnalati sono tutti in capitoli precedenti.
- Capitolo 19: pagine fisiche 289–311. Controllo visivo di tutte le 23 pagine; corretti ritagli tagliati (slide 15, 30, 64), un titolo spezzato e lo pseudocodice diviso fra pagine.
- `check_coverage.py`: slide 1–83 citate, 19 figure presenti, 1 riquadro `[Fuori slide]` regolare, nessuna formula attributiva, 20 blocchi elencati e letti.
- `migrate_annotations.py --render-check`: 58/58 annotazioni (note, evidenziazioni, tratti) ricollocate con certezza sulle stesse pagine 176–232; PNG di controllo esaminati a campione. Dopo conferma dell'utente, `--install` eseguito: `Dispensa_Deep_Learning.pdf` sostituito (311 pagine, 58 annotazioni: 45 FreeText, 7 evidenziazioni, 6 tratti a mano). Backup del PDF precedente in `_archivio/Dispensa_prima_migrazione_annotazioni_2026-12-03/`.
