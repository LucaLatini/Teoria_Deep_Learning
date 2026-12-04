# Verifica revisione completa — `Dispensa_Deep_Learning.tex`

**Data:** 2026-11-29  
**Ambito:** Revisione completa in ordine dei capitoli 1–18 di `Dispensa_Teoria/Dispensa_Deep_Learning.tex`, pulizia degli spazi residui, ricompilazione con doppio passaggio `xelatex` in `Dispensa_Teoria/Dispensa_Deep_Learning.pdf` e migrazione di tutte le 49 annotazioni personali.

## 1. Backup di sicurezza

- Copia prima della revisione completa (stato post-`Pulizia_fonti`, 288 pagine, 49 annotazioni): `_archivio/Dispensa_prima_revisione_completa_2026-11-29/`.
- Backup precedente alla pulizia delle fonti (314 pagine, 49 annotazioni originali): `_archivio/Dispensa_prima_revisione_fuori_slide_2026-11-29/`.
- Nessuna modifica effettuata in `Dispensa_Teoria/originali/` né alle regole aggiornate in `Dispensa_Teoria/00_Istruzioni_Appunti_LaTeX.md` / `00_Istruzioni_Appunti_LaTeX.md` / `00_Istruzioni_Appunti.md`.

## 2. Interventi per capitolo (1–18 in ordine)

1. **Capitolo 1 — MLP:** sostituito il calcolo multi-riga BCE/`4^{-10}` con un micro-chiarimento compatto (`[Fuori slide — Chiarimento]`) di 3 righe; rimosso il riferimento orfano in `F01-B0244` (gradiente MSE).
2. **Capitolo 2 — CNN (BatchNorm slide 78–79):** riallineata la notazione a `\gamma, \beta` e alle statistiche di popolazione delle slide (`\mu_{\mathrm{population}}, \sigma^2_{\mathrm{population}}`); rimossi i residui esempi numerici inventati (BatchNorm inferenza ed EMA `2, 4 -> 2.2`) mantenendo un micro-box `[Fuori slide — Chiarimento]` sulle posizioni spaziali convoluzionali.
3. **Capitolo 3 — RNN:** corretto il testo pendente in `F03-B0107..B0112` (uscita `Vh_t` con `r` componenti); rimosso il mini-esempio inventato `W=2, J_t=2` nella nota sulla slide 28.
4. **Capitolo 4 — TCN:** verificato contro slide e trascrizioni; nessuna incongruenza o riferimento orfano.
5. **Capitolo 5 — Transformer:** rimosso il riferimento residuo `"Nell'esempio la prima query ha score 2..."` e ricomposto il frammento troncato in `F04-B0250..B0253` (`usa i pesi per combinare i value`).
6. **Capitolo 6 — GNN:** corretti i simboli `F_{\ell-1} F_\ell` e la nota sulla slide 21; rimossi i riferimenti orfani `"nell'esempio numerico della sezione successiva"` (slide 21), `"Il nodo 2"` (impostazione transduttiva, `F05-B0272`) e `"Se N=3, F_o=2, \beta=(2/11,1/11,8/11) ... (26/11, 10/11)"` (`6.17.3`, `F05-B0314`); introdotte le equazioni nude della slide 22 e rimossi gli esempi inventati in GAT (`W=\operatorname{diag}(2,1)`, `F=4, F'=3 -> 18`).
7. **Capitolo 7 — Autoencoder:** integrata la motivazione orale da `11-11.txt` prima del box sulla derivata L1 e convertiti in `[Fuori slide — Chiarimento]` i box sulla derivata L1 e sul collasso nel denoising.
8. **Capitolo 8 — VAE:** ripristinata in `8.6.1` la definizione del valore atteso (`\mathbb{E}_{z\sim q(z\mid x)}[a(z)]`) e della costante `c`, eliminando la frase troncata `"Per c indipendente da z,."`; ripristinati `8.10.1` (notazione `f_{\mathrm{ENC}}(x;\theta)` della slide 23 con `[Fuori slide — Nota di notazione]`) e `8.11.2` (intuizione orale della ricostruzione con `[Fuori slide — Chiarimento]` su decoder gaussiano/MSE e correzione `l'uscita deterministica del decoder`).
9. **Capitolo 9 — GAN:** verificato integralmente contro le slide 32–53 di `08 VAE GAN.pdf` e `17-11.txt`; nessuna incongruenza di contenuto.
10. **Capitolo 10 — VQ-VAE:** contestualizzato alla spiegazione orale (`19-11.txt`) il confronto `70.000` vs `80.000` eliminando `"Nell'esempio discusso"`; collegato esplicitamente alla figura della slide 29 (`32x32`, `K=512`, codifica entropica Huffman/aritmetica) il calcolo dei bit.
11. **Capitolo 11 — PixelCNN:** ripristinata in `11.5.1` la funzione obiettivo della slide 47 (`\mathcal L(\theta_z)=-\sum_{i,j}\log p_{\theta_z}(z_{i,j}\mid z_{<i,j})`) che risultava mancante rispetto alla frase `"La slide 47 usa la somma"`; esplicitato in `11.5.2` il sottinteso softmax dello pseudocodice della slide 49.
12. **Capitolo 12 — Gumbel-Softmax:** uniformato il tag `[Fuori slide — Nota di notazione]` sulle slide 59–61; esposti nel testo principale i valori mostrati nella slide 60 (`(0.62, 0.10, 0.28)`, `(0.98, 0.003, 0.017)`, `(0.71, 0.22, 0.07)`) spostando la verifica numerica esatta nel box `[Fuori slide — Nota sui valori della slide 60]`.
13. **Capitoli 13–14 — Self-supervised learning & Apprendimento contrastivo:** verificati contro `11 Self Supervised Updated.pdf` (pp. 4–54) e `26-11.txt`; notazioni di Chopra (2005), Triplet loss e InfoNCE allineate alle slide.
14. **Capitolo 15 — SimCLR:** rimosso il riferimento orfano `"ritroviamo la probabilità e/(e+2)"` (legato a un esempio numerico eliminato nel capitolo 14), mantenendo il confronto qualitativo softmax vs MSE coerente con le slide e `26-11.txt`.
15. **Capitoli 16–18 — Barlow Twins, Reti siamesi/DINO, CLIP:** verificati contro `11 Self Supervised Updated.pdf` (pp. 63–77) e `26-11.txt`; nessuna incongruenza residua.

## 3. Pulizia globale e compilazione

- **Spazi bianchi:** normalizzate le sequenze di righe vuote residue lasciate dalle rimozioni precedenti (`12912 -> 12478` righe, massimo `1` riga vuota consecutiva al di fuori degli ambienti verbatim), verificando l'identità esatta di tutte le righe non vuote.
- **Integrità LaTeX:** `361` etichette `\label`, `0` riferimenti mancanti, `0` immagini mancanti, ambienti bilanciati.
- **Compilazione (`xelatex` doppio passaggio):**
  - Codice d'uscita `0` in entrambi i passaggi;
  - Pagine risultanti: `288`;
  - Warning / errori critici / `Overfull` / occorrenze `??` nel PDF: `0`.

## 4. Migrazione e verifica delle 49 annotazioni personali

Tutte le **49 annotazioni** originali (`_archivio/Dispensa_prima_revisione_fuori_slide_2026-11-29/Dispensa_Deep_Learning.pdf`) sono state ancorate ai blocchi statici corrispondenti nel nuovo PDF e verificate visivamente sulle pagine renderizzate:

- **6 evidenziazioni (`Highlight`):** `#01` (p. 176, riallineata al testo superstite dopo la pulizia), `#23` (p. 193), `#24` (p. 194, riallineata alla proiezione lineare GAT), `#25` (p. 208), `#30` (p. 215, campo di correzione denoising), `#39` (p. 227).
- **38 note testuali (`FreeText`):** ripristinati correttamente gli ancoraggi di `#27` (norma `L_1`, p. 212), `#28` e `#29` (attorno a `L_{\mathrm{DAE}}`, p. 213, precedentemente scambiati su p. 209/211), `#36` (accanto a `\mathbb{E}[a(z)]` in `8.6.1`, p. 225) e sistemate le spaziature visive su p. 181 (`#10`/`#11`), p. 182 (`#16`), p. 217 (`#33`/`#34`), p. 226 (`#38`) e p. 227 (`#42`).
- **5 tratti a mano (`Ink`):** `#43`–`#47` attorno a `J_{\mathrm{VAE}}` su p. 230, traslati rigidamente dell'offset esatto della formula insieme alle etichette `#48`–`#49`.

## 5. Audit sistematico su tutte le trascrizioni e slide di teoria (2026-11-30)

È stato eseguito un controllo incrociato sistematico dei capitoli 1–18 rispetto a tutte le **14 trascrizioni di teoria** (`2026-09-24_Teoria_MLP.txt`, `01-10.txt`, `06-10.txt`, `8-10.txt`, `16-10.txt`, `20-10.txt`, `29-10.txt`, `30-10.txt`, `11-11.txt`, `12-11.txt`, `17-11.txt`, `19-11.txt`, `24-11.txt`, `26-11.txt`; esclusi i materiali di laboratorio e il modulo introduttivo separato) e a tutti i **9 file PDF di slide di teoria** della dispensa (`02_MLP.pdf`, `03_conv.pdf`, `04_rnn.pdf`, `Transformer.pdf`, `06 GNN.pdf`, `Autoencoders.pdf`, `08 VAE  GAN.pdf`, `09 Discrete AI VQVAE and PixelCNN.pdf`, `11 Self Supervised Updated.pdf`), esaminando tutte le differenze rispetto alla versione pre-pulizia.

### Interventi di completamento e raccordo applicati

1. **Capitolo 1 — MLP (`02_MLP.pdf`, `01-10.txt`):**
   - `F01-B0341`: esplicitato il motivo orale dello scaling per il *fan-in* (mantenere contenuta la scala dell'uscita quando si sommano molti ingressi).
   - `F01-B0360..B0361`: risolto il riferimento rimasto pendente a «il riscalamento» in fase di test nel dropout spostando la precisazione in un micro-box `[Fuori slide — Chiarimento]` sull'inverted dropout / compensazione di scala e sull'approssimazione della media dell'ensemble in reti non lineari.
2. **Capitolo 2 — CNN (`03_conv.pdf`, `06-10.txt`, `8-10.txt`):** verificati i calcoli delle slide (`3072`, `1,573,376`, `150,528`, `1/9 -> 109`, `VGG16` `138M`, `ResNet` skip/somma gradienti); nessuna modifica necessaria.
3. **Capitolo 3 — RNN (`04_rnn.pdf`, `16-10.txt`):** ripristinata in `F03-B0282..B0285` (`3.17.1`, p. 132 fisica / 130 stampata) la spiegazione del percorso additivo del *cell state* `C_t = f_t \odot C_{t-1} + i_t \odot \widetilde C_t` modulato dal *forget gate* `f_t` per evitare i prodotti ripetuti per `W` e le derivate di `\tanh` lungo molti passi; confermata inoltre l'esclusione orale di `16-10.txt` sugli esempi numerici lineari AR.
4. **Capitolo 4 — TCN (`Transformer.pdf`, `20-10.txt`):** aggiunto in `F04-B0069..B0071` (`4.5.1`, p. 142 fisica / 140 stampata) un micro-box `[Fuori slide — Chiarimento]` con il richiamo alla regola incrementale del campo recettivo delle CNN (`r_\ell = r_{\ell-1} + (k_\ell - 1)d_\ell`, `r_0 = 1`, `s_\ell = 1`) prima della tabella `1+2\cdot 1`, `3+2\cdot 2`, `7+2\cdot 4`.
5. **Capitolo 5 — Transformer (`Transformer.pdf`, `20-10.txt`):** ripristinato in `F04-B0315..B0316` (p. 163 fisica / 161 stampata) il richiamo orale di `20-10.txt` sul peso dominante del blocco MLP/FFN nei Transformer su larga scala (~`80%` dei parametri nei casi usuali); confermate le altre riduzioni (inclusi LayerNorm e `1/\sqrt{d_k}`).
6. **Capitolo 6 — GNN (`06 GNN.pdf`, `29-10.txt`, `30-10.txt`):**
   - `F05-B0103..B0105` (p. 177 fisica / 175 stampata): ripristinata la nota sull'associatività `(\widehat S H)W = \widehat S(HW)` e sull'impatto computazionale discusso a lezione (`F_\ell < F_{\ell-1}`).
   - `F05-B0361..B0362` (p. 195 fisica / 193 stampata): ripristinato un micro-box `[Fuori slide — Chiarimento]` sulla scomposizione `a = [a_L \Vert a_R]` in GAT (`a^\top [h_i^W \Vert h_j^W] = a_L^\top h_i^W + a_R^\top h_j^W`), necessaria per collegare la definizione di GAT alla successiva discussione su GATv2 e attenzione statica.
   - `F05-B0394..B0396` (p. 196 fisica / 194 stampata): aggiunto il richiamo orale ai coefficienti `\alpha_{ij}` visti come matrice di adiacenza «soft» appresa dai dati in luogo del termine fisso della GCN.
7. **Capitoli 7–18 (`Autoencoders.pdf`, `08 VAE  GAN.pdf`, `09 Discrete AI VQVAE and PixelCNN.pdf`, `11 Self Supervised Updated.pdf`, `11-11.txt`, `12-11.txt`, `17-11.txt`, `19-11.txt`, `24-11.txt`, `26-11.txt`):** verificati integralmente rispetto ai diff semantici e alle fonti; confermata l'assenza di ulteriori tagli impropri o riferimenti orfani.

### Verifica finale post-audit

- **Igiene LaTeX (`Dispensa_Teoria/Dispensa_Deep_Learning.tex`):** `12482` righe, massimo `1` riga vuota consecutiva fuori dagli ambienti verbatim (`0` occorrenze `\ge 2`), `361` etichette `\label`, `0` riferimenti mancanti (`\ref`/`\hyperref`).
- **Compilazione (`xelatex` doppio passaggio):** `Pass1=0`, `Pass2=0`, `288` pagine in `Dispensa_Teoria/Dispensa_Deep_Learning.pdf`, `0` errori fatali, `0` `Overfull`, `0` warning, `0` caratteri mancanti, `0` occorrenze `??`.
- **Annotazioni personali:** tutte le **49 annotazioni** originali migrate e verificate senza testi fuori pagina su `24` pagine annotate, con ispezione visiva diretta di `18` pagine renderizzate (pagine modificate `36, 38, 132, 142, 163, 177, 195, 196` e pagine annotate chiave `176, 177, 178, 181, 182, 194, 213, 217, 225, 227, 230`).
