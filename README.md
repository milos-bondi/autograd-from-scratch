# Autograd from Scratch

Un motore di **differenziazione automatica** (autograd) scritto da zero in Python: prima su numeri scalari, poi su tensori NumPy con broadcasting. Con questo motore costruisco e alleno una rete neurale, e confronto velocità e risultati con **PyTorch**.

> 🚧 Work in progress

## Obiettivi
- [ ] `Value`: scalare che registra il grafo computazionale
- [ ] Visualizzazione del grafo (Graphviz)
- [ ] Backpropagation automatica con ordinamento topologico
- [ ] Operazioni: `+ - * / **`, `exp`, `log`, `tanh`, `relu`, con gradienti verificati contro PyTorch
- [ ] Mini libreria di reti neurali (`Neuron`, `Layer`, `MLP`, `SGD`)
- [ ] Training sul dataset "two moons"
- [ ] `Tensor`: lo stesso autograd su array NumPy, con broadcasting
- [ ] Benchmark: scalari vs tensori vs PyTorch

## Risultati
| Implementazione | Accuratezza (moons) | Tempo per 100 passi |
|---|---|---|
| `Value` (scalari) | – | – |
| `Tensor` (NumPy) | – | – |
| PyTorch | – | – |

<!-- ![Decision boundary](results/moons_scalar.png) -->
<!-- ![Grafo computazionale](results/graph.svg) -->

## Come eseguirlo
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Struttura
```
src/minigrad/   la libreria (value, viz, nn, optim, tensor)
tests/          un file di test per esercizio, numerati
examples/       script che USANO la libreria (training, benchmark)
notebooks/      esplorazione
results/        grafici e metriche
```

## Cosa ho imparato
_Da scrivere alla fine del progetto._
