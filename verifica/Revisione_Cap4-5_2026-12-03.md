---
tipo: verifica
data: 2026-12-03
capitoli: [4 TCN, 5 Transformer]
backup: _archivio/Dispensa_prima_revisione_cap4-5_2026-12-03/
---

# Revisione dei capitoli 4–5 rispetto a slide e trascrizione (3 dicembre 2026)

## Fonti lette per intero
- `Transformer.pdf`, pp. 1–63 (slide stampate 1–44): testo, annotazione personale (p. 33) e PNG di p. 11, 13 (con ritaglio ad alta risoluzione), 33, 50; le restanti pagine con formule sono state lette dal testo estratto.
- `20-10.txt`, 22 blocchi, per intero.
- Esclusi i file di laboratorio e il modulo introduttivo.

## Esito
Compilazione di verifica (2 passate, PDF temporaneo): 0 errori fatali, 0 Overfull, 0 caratteri mancanti, 0 riferimenti indefiniti, 0 `??`; 311 pagine. Migrazione delle annotazioni simulata: 58 su 58 ricollocate con certezza.

### Capitolo 4 — TCN
- Corretto un refuso nella formula della convoluzione 1D (`x*(t-i)` → `x_{t-i}`) e un dato errato: la tabella «cambiamenti bruschi» della slide 13 riporta dispersione 0,25 %, non 0,24 %.
- Rimossi due esempi inventati: 8 filtri → 104 parametri; campo recettivo 29 con tre blocchi. La formula multicanale `Y_{t,o}` (simboli non presenti nelle slide) è ora in `[Fuori slide — Nota di notazione]`.
- Reintegrate dalla trascrizione: origine della convoluzione nei segnali temporali, kernel piccoli e dilatazione come nuovo iperparametro, struttura della TCN semplificata (conv1d, dilatazione crescente, proiezione lineare finale), causalità non autoregressiva.

### Capitolo 5 — Transformer
- Rimossi esempi numerici inventati: codifica posizionale con `e_1=(0.2,0.4)`, esempio FFN con D=2, F=3, conteggi 100/200 token e otto teste, esempio «componenti uguali a 5». Le derivazioni della LayerNorm (media degli scarti nulla, varianza `v/(v+ε)`) sono ridotte a un `[Fuori slide — Chiarimento]`.
- Mancava la risposta della slide 40 sulla quantile loss: aggiunti il significato di τ, il peso 9× per τ=0,9 e la tendenza a sovrastimare, l'asimmetria (slide 38–41); aggiunta la robustezza della MAE agli outlier (slide 34).
- Reintegrate dalla trascrizione: encoder/decoder composti dallo stesso blocco e ChatGPT come decoder, codifica posizionale fissa con indice sommato, scopo della LayerNorm (1000 contro 1) e esempio di γ, attention come combinazione lineare con coefficienti calcolati al volo, multi-head come ripetizione dell'idea dei kernel, sintesi finale TCN/Transformer della slide 32.

## Lasciato invariato (scelta esplicita)
- Capitolo 4: esempio «Asimov» (slide 8) e verifica del primo prodotto: i numeri coincidono con la slide. Tabella di campo recettivo 1–3–7–15 (dalle dilatazioni 1, 2, 4 della slide 11).
- Capitolo 5: formule dei parametri di MHA e FFN (`4HDd_k`, `2DF`), derivate dalle matrici della slide 27 e 29; esempio con [CLS] a tre token (conteggio banale); note correttive su slide 28 e 40; legame con le annotazioni di slide 27 (risposta già presente).
- Trascrizione: «Elon Musk» e «nano banana» mantenuti come nell'audio; la cifra «80 % nei parametri del MLP» riportata come dichiarazione orale.
