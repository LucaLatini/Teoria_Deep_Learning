---
tipo: verifica
data: 2026-12-03
capitoli: [6 GNN]
backup: _archivio/Dispensa_prima_revisione_cap6_2026-12-03/
---

# Revisione del capitolo 6 (GNN): confronto con slide e trascrizioni (3 dicembre 2026)

## Fonti lette per intero
- `06 GNN.pdf`, pagine PDF 1–58 (slide stampate 1–56): testo estratto e annotazioni personali (pagine 21, 40, 47). PNG controllati: pagine 21, 23, 25, 26, 28, 29, 40 e 55. Le pagine 59–62 (riferimenti) sono escluse.
- `29-10.txt`, blocchi T001–T020, e `30-10.txt`, blocchi T001–T016, letti per intero, compresi recap e domande d'aula.
- Restano esclusi i file di laboratorio e il modulo introduttivo.

## Correzioni (righe 8078–10066 del `.tex`)
- **Esempi numerici inventati, rimossi:** finestra 3×3 con media 5 (slide 5); `p(z)=1−z/2` (slide 24); valori di Chebyshev per `z=1/2` e riscalatura di `0,1,2` (slide 26); tensore `4×24×3` con 288 coordinate (slide 39); teste `3×4=12` e `(1,2)+(3,4)` (slide 46); stato meteo con «tre posizioni e due variabili» (slide 53).
- **Simboli estranei, rimossi:** formula GraphCast `X̂_{t+Δ}=f_θ(X_{t−Δ},X_t;G_geom)` con `N_g` e `F_m`, sostituita dalla descrizione della figura della slide 53. Rimosso l'autovettore `(√d_1,…,√d_N)` (slide 25).
- **Riquadro esterno pesante:** il riquadro West Nile, con link a OMS e DOI e dati biologici esterni, diventa un `[Fuori slide — Chiarimento]` di tre righe.
- **Formule attributive:** «Come osservato a lezione» (slide 22) e «A lezione…» (slide 45).
- **Refusi:**
  - Nel caso non orientato «non è richiesta l'esistenza di un unico cammino» era una resa errata dell'audio: ora il testo dice che la connessione vale in entrambi i versi.
  - È stata eliminata la frase duplicata sulla numerazione di ℓ (slide 21).
  - Il prefisso `[Fuori slide --- Chiarimento]` è stato uniformato a «—».
- **Pesi dell'adiacenza:** ripristinata la versione orale (valori continui fra 0 e 1, con il caso binario usato per semplicità) al posto della negazione esterna.
- **Contenuti orali reintegrati:**
  - correlazione e convoluzione nelle CNN (29/10, T001);
  - esempio di ripasso con tre nodi `(1,1,0)·(h_1,h_2,h_3)` e fattore 1/2 come media e smoothing (30/10, T002–T003);
  - teorema della convoluzione nel dominio di Fourier (T010);
  - autovettori del Laplaciano come armoniche e «atto di fede» (T013–T014);
  - costo degli autovettori su grafi con milioni di nodi (T014 e piè di pagina della slide 25);
  - imparare i coefficienti del polinomio equivale a imparare il kernel (T014);
  - rete di 20 strati impedita dall'over-smoothing e GCN «educativa» (30/10, T010);
  - analogia GAT/GCN come LSTM/RNN (T003);
  - uso frequente dell'attention standard, più parametri e masked attention come vero tratto distintivo (T014–T015);
  - GraphCast: simulazioni di ore o giorni, geometria nell'adiacenza, strati impilati, modello molto grande (T015).
- **Tabella della slide 47:** aggiunte le righe che mancavano su struttura in ingresso, codifica della posizione e inductive bias.

## Lasciato invariato (scelta esplicita)
- I riquadri «Precisazione/Nota sulla slide» con titolo restano nello stile già accettato nei capitoli 3–5: correlazione e convoluzione, equivarianza, adiacenza normalizzata e Laplaciano, dimensioni della slide 21, convenzioni vettoriali, link prediction, maschere, GATv2, GraphCast.
- Le brevi osservazioni nel corpo sul grafo a quattro vicini contro il kernel 3×3 e su SVD contro decomposizione spettrale sono rimaste. Restano anche la nota che l'identità polinomiale vale per qualsiasi segnale e il conteggio `F'F+2F'`: sono rettifiche puntuali di imprecisioni orali o dimensioni ricavabili dalle slide.
- La formula GATv2 con `W̃`, `ã` e `D_a` resta: distingue la notazione da quella della GAT.
- **Trascrizione:** il nome «Cullicoides simicola» resta segnalato come incerto. L'audio probabilmente intende *Culicoides imicola*, ma il contesto non è univoco.

## Controlli
- Doppia compilazione XeLaTeX su PDF temporaneo: 0 errori fatali, 0 Overfull, 0 caratteri mancanti, 0 riferimenti indefiniti, 0 `??`; 311 pagine. Le pagine modificate (174, 177, 178, 185, 189, 191, 195, 197) sono state controllate visivamente.
- `check_coverage`: 21 figure presenti, nessuna formula attributiva. Le slide non citate (1–3, 29, 40, 51) sono titoli, agenda o divisori di sezione.
- Simulazione della migrazione delle annotazioni: 52 su 58 ricollocate con certezza e 5 da verificare (p. 179, 180, 188, 193). Una evidenziazione non è stata ritrovata: copre la frase sulla normalizzazione `1/√(d̂_i d̂_j)` a p. 176, ancora presente ma andata a capo in modo diverso. Dopo la conferma dell'utente il PDF è stato installato (`--install --allow-partial`). Il PDF precedente è salvato in `_archivio/Dispensa_prima_migrazione_annotazioni_2026-12-03_190704/`. L'evidenziazione di p. 176 è stata ricreata a mano sulla stessa frase, con colore e opacità dell'originale: ora le annotazioni sono di nuovo 58. Le 5 annotazioni «da verificare» sono state controllate sui PNG e stanno accanto al testo giusto. L'evidenziazione di p. 193 sfora di due lettere («Au») sulla frase successiva.
