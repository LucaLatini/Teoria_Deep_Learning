---
tipo: verifica
data: 2026-12-04
capitoli: [3 RNN, 10 VQ-VAE]
backup: _archivio/Dispensa_prima_revisione_cap3_cap10_BPTT_VQVAE_2026-12-04/
---

# Revisione mirata dei capitoli 3 e 10 (4 dicembre 2026)

## Fonti lette
- `04_rnn.pdf`, slide 25–29 (testo e PNG della slide 27) e `16-10.txt` blocchi T014–T016 (BPTT, sovrapposizione degli effetti, catena ∂h₃/∂h₀, vanishing gradient).
- Capitolo 10: testo del `.tex` attorno alle sezioni sul commitment e sul passo di training; fonti già lette nella revisione del 04/12 (`19-11.txt`, `24-11.txt`, slide 25–28).

## Capitolo 3 — derivazione matriciale della BPTT
**Valutazione.** Gli elementi `g`, `D_t`, `δ_t`, le formule `∇_V L = g h₃ᵀ`, `δ_t = D_t Wᵀ δ_{t+1}`, `∇_W L = Σ δ_t h_{t-1}ᵀ` e la catena `J₃J₂ = D₃WD₂W` non compaiono né nelle slide né nella lezione. Erano circa 100 righe su quattro sottosezioni, con simboli nuovi: oltre il limite di 2–4 righe e contro il divieto di derivazioni esterne multi-riga. Per lo studio d'esame nascondevano le formule realmente scritte dal docente.

**Intervento.**
- Rimosse le sottosezioni `f03-r423`, `f03-r440`, `f03-r465` e la nota di notazione su `g`, `D_t`, `δ_t`. Nessun `\ref`/`\hyperref` puntava a queste etichette (l'indice del capitolo rinvia solo alle `\section`).
- Aggiunto un riquadro `[Fuori slide — Chiarimento]` di 3 righe, a parole e senza simboli nuovi: prodotto esterno per V; contributo per passo e somma per W e U.
- Mantenuti: formule della slide 27; spiegazione V contro W/U e sovrapposizione degli effetti (riscritta senza `δ_t`, con la distinzione fra somma dei contributi e prodotto lungo la catena); nota su `k=0` e `h₀`; aggiunta dalla lezione che `h₀` si pone a zero oppure si apprende.
- Slide 28: sottosezione `f03-r557` con la catena ∂h₃/∂h₁ = ∂h₃/∂h₂ · ∂h₂/∂h₁ e la sua generalizzazione ∂h_t/∂h_k come prodotto di derivate, senza `J_t`.
- `J_t = D_t W` e `D_t = diag(φ'(a_t))` richiamati in una `[Fuori slide — Nota di notazione]` di 2 righe, subito prima del riquadro sulla norma spettrale. I limiti 1 e 1/4 e la nota «il limite non vale senza W» sono invariati.
- Uniformato il prefisso dei 4 riquadri `[Fuori slide]` del capitolo (il carattere «—» al posto di `---`), come richiesto da `check_coverage`.

## Capitolo 10 — alternanza encoder/codebook e stop-gradient
**Valutazione.** C'era una tensione apparente fra la frase orale («non si possono imparare insieme… avanti e indietro») e il paragrafo di implementazione («un solo backward… aggiorna insieme encoder, decoder e codebook»). Sono due livelli diversi: intuizione contro implementazione.

**Intervento.** Una frase in coda al paragrafo orale: è l'intuizione concettuale; nell'implementazione delle slide (sezione 10.7) l'alternanza è affidata allo stop-gradient, per cui ogni termine muove soltanto i propri parametri e un solo passo dell'ottimizzatore li aggiorna tutti insieme. Il paragrafo di implementazione è invariato.

## Controlli
- Doppia compilazione XeLaTeX su copia in cache: 0 errori fatali, 0 Overfull, 0 caratteri mancanti, 0 riferimenti indefiniti, 0 `??`; 311 pagine (una in meno nel Cap. 3). Controllate visivamente le pagine con le modifiche (Cap. 3, sezioni 3.10–3.11; Cap. 10, sezione 10.6–10.7).
- `check_coverage` capitoli 3 e 10: riquadri `[Fuori slide]` conformi, nessuna formula attributiva, figure presenti.
- PDF annotato installato con `migrate_annotations.py --install`: 58 annotazioni su 58 ricollocate con certezza (45 FreeText, 7 Highlight, 6 Ink), pagine delle annotazioni scalate di 1 (176–232 → 175–231). Include le modifiche dei capitoli 10–18. Backup del PDF precedente: `_archivio/Dispensa_prima_migrazione_annotazioni_2026-12-04_111334/`.

## Lasciato invariato
- Prefissi con `---` nei riquadri `[Fuori slide]` dei capitoli 1–2 e 4–8 (stesso rendering, fuori dall'ambito di questa richiesta).
