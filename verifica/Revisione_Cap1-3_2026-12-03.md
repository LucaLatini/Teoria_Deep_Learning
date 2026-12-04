---
tipo: verifica
data: 2026-12-03
capitoli: [1 MLP, 2 CNN, 3 RNN]
backup: _archivio/Dispensa_prima_revisione_cap1-3_2026-12-03/
---

# Revisione dei capitoli 1–3 rispetto a slide e trascrizioni (3 dicembre 2026)

## Fonti lette per intero

| Capitolo | Slide | Trascrizioni |
|---|---|---|
| 1 MLP | `02_MLP.pdf`, pp. 1–57 (testo, 159 annotazioni, PNG di 4, 8, 15, 24, 29, 34, 37, 40, 47, 49, 50) | `2026-09-24_Teoria_MLP.txt` (1 blocco), `01-10.txt` (16 blocchi) |
| 2 CNN | `03_conv.pdf`, pp. 1–93 (testo, annotazioni, PNG di 32, 34, 38, 47, 74) | `06-10.txt` (21 blocchi), `8-10.txt` (23 blocchi) |
| 3 RNN | `04_rnn.pdf`, pp. 1–37 (testo, annotazioni, PNG di 18, 22, 27, 28) | `16-10.txt` (21 blocchi) |

Esclusi: laboratori, `logreg.pdf`, `machine learning.pdf`, `pytorch_slides.pdf`, `02-10.txt`, `2026-09-25_Lab_PyTorch.txt`.

## Esito

Compilazione di verifica (2 passate, PDF temporaneo): 0 errori fatali, 0 Overfull, 0 caratteri mancanti, 0 riferimenti indefiniti, 0 `??`; 310 pagine. Migrazione delle annotazioni personali simulata: 58 su 58 ricollocate con certezza (PDF annotato non sostituito).

### Capitolo 1 — MLP
Struttura e formule fedeli. Corretto: paragrafo orfano sui bias in testa alla sezione 1.5 (ora riquadro `[Fuori slide — Nota di notazione]` dopo la nota sulla slide 30); riquadro derivazione del margine (3 passi con simboli nuovi) ridotto a un `[Fuori slide — Chiarimento]`. Reintegrati dalla trascrizione: analogia biologica e saturazione della sigmoide (score 5 contro 100), cenno storico su sigmoide/tanh e ReLU, affermazione della slide 32 (più strati spesso meglio, a parità di potere rappresentazionale) e regola «più è grande, meglio è», intuizione del dropout, probabilità di drop per strato e robustezza (1–5 punti), esempio di memorizzazione in ChatGPT.

### Capitolo 2 — CNN
Rimossi gli esempi numerici inventati (parametri 3×3×32→64, patch [1,2]/[3,4], matrici del global average pooling con pesi scelti, conteggi 10250/170, C=64 per VGG, shortcut 1×1 64→128, venti fattori 0.5 e 2). Ridotti a `[Fuori slide]`: regola incrementale del campo recettivo, derivate del pooling, gradiente della connessione residua. Corrette citazioni non fedeli (definizione di Computer Vision, flattening della slide 16, «figura 74» → slide 70) e tolti elenchi esterni (SIFT/SURF/AdaBoost, filtri di Gabor, retina a tre coni). Reintegrati: continuità spaziale (slide 24), ispirazione biologica e flussi what/where (slide 18), perché la condivisione dei pesi dà invarianza, collocazione del risultato (correlazione/convoluzione), motivazione di Leaky ReLU/ELU, transfer learning e fine-tuning, pooling e campo recettivo, ImageNet/AlexNet/LeNet, 11×11 e campo recettivo, percorso sicuro del gradiente in ResNet, punti della slide 74 sul covariate shift.

### Capitolo 3 — RNN
Reintegrate le formule della slide 27 (BPTT) assenti dal testo, con la lettura della trascrizione (sovrapposizione degli effetti, V contro W e U); aggiunta una `[Fuori slide — Nota di notazione]` per g, D_t, δ_t. Rimossi gli esempi inventati (0.5 s → 2 Hz, residuo 135−120−10, serie 100/110/120, intervallo [120,140], 2^10 e 2^20, tabella sigmoide con ln 3, tanh'(2), tabella mesi/distanza coseno-seno). Ridotte a riquadro la distanza fra mesi e le norme spettrali. Reintegrati: RNN come tecnica datata, Google Translate, video con CNN+RNN, weight sharing, limite delle sequenze lunghe e ruolo del Transformer, gate regolati come una RNN. Corretto `c_t` → `C_t`.

## Lasciato invariato (scelta esplicita)
- Capitolo 1: calcoli della slide 15 e 18 (derivati dai numeri della slide), derivata della sigmoide e identità della tanh (derivazioni brevi, collegate alle annotazioni), note di correzione delle slide già presenti.
- Capitolo 2: tabella dimensioni VGG16 e conteggi dei 138 M di parametri (verificano le cifre della slide 64), formula delle dimensioni di uscita e del pooling.
- Capitolo 3: derivazione matriciale della BPTT (δ_t, D_t) e delle Jacobiane, mantenuta il 03/12 come nota di notazione. **Risolto il 04/12:** ridotta a un riquadro `[Fuori slide — Chiarimento]`, vedi `Revisione_mirata_Cap3-10_2026-12-04.md`.
- Dubbi sulla trascrizione ASR: «Bitzner Mechanic» interpretato come McCulloch–Pitts, «LENEC»/«UGG» come LeNet/VGG; cifre di energia del cervello (20 «months») non riportate perché incerte.
