## 4) Consommer les données — `TelemacDataset` (avec normalisation & splits)

### 4.1 Principe général

`TelemacDataset` lit :

* le **graphe statique** (maillage) depuis `.../{dataset_name}_base.bin`,
* les **données dynamiques** (paires `(x_t, y_t)`) depuis un ou plusieurs `.pkl`.

À chaque item, il **clone** le graphe de base et construit les tenseurs d’entrée/sortie :

* `g.ndata['x'] = concat( g.ndata['static'] [N,6], x_t [N,3] )` → **`[N,9]`**
* `g.ndata['y'] = y_t` → **`[N,3]`**
* `g.edata['x']` → **`[E,3]`** (inchangé)

> Rappel : `x_t = [h,u,v]`, `y_t = [Δh,Δu,Δv]` (différence **sans** `/dt`), et **0** sur les nœuds à CL.

---

### 4.2 Normalisation (activable via `normalize=True`)

**Quoi normaliser ?**

* **Dynamique (recommandé)** : `x_t` (`[N,3]`) et `y_t` (`[N,3]`)
* **État statique (optionnel)** :

  * **one-hot CL (4)** → *ne pas normaliser* (reste 0/1)
  * `strickler (1)`, `z (1)` → *peuvent* être normalisés
* **Arêtes (optionnel)** : `g.edata['x'] = [dx, dy, ||Δ||]`

**Comment sont calculées les stats ?**

* **Uniquement sur le split `train`**, **par colonne** (ex. `μ_h, σ_h`, etc.).
* Réutilisées **telles quelles** sur `val` et `test` (anti “data leakage”).

**Formule (standardisation)**

```
x_norm = (x - μ) / σ
x = x_norm * σ + μ   # pour dénormaliser
```

**Persistance**

* Selon l’implémentation, les stats peuvent être **sauvegardées** (ex. JSON dans `ckpt_path`) et **rechargées** automatiquement (pratique pour relancer un entraînement identique).

**Conseils**

* Commence par normaliser **seulement** `x_t` et `y_t`.
* Laisse les 4 colonnes one-hot **brutes** (0/1).
* Si `σ≈0` sur une colonne (quasi constante), force `σ=1` pour éviter NaN.

---

### 4.3 Splits `train` / `val` / `test` (utilité)

* **train** : apprend les poids **et** sert à **estimer les stats** de normalisation.
* **val** : ajuste hyperparamètres / early-stopping (jamais pour recalculer des stats !).
* **test** : *perf finale* uniquement (aucun réglage dessus).

**Bonnes pratiques (séries temporelles)**

* Faire des **splits par blocs de temps** (pas au hasard) pour évaluer la **généralisation future**.
* Éviter de mélanger des **configurations CLI/scénarios** très différents entre train et test si tu veux mesurer une vraie généralisation.

---

### 4.4 API (paramètres usuels)

* **Chemins**

  * `data_dir` → **fichier** `.../_base.bin`
  * `dynamic_data_file` → **un** `.pkl` (dataset “simple”)
  * `dynamic_data_files` → **liste** de `.pkl` (dataset “séquentiel”)

* **Fenêtrage**

  * (simple) `num_steps`, `stride`, `starting_ts`
  * (séquentiel) `sequence_length`, `overlap` (ex. `K=8`, `overlap=7` ⇒ stride=1)

* **Divers**

  * `split` ∈ {`"train"`, `"val"`, `"test"`}
  * `normalize` : `True/False`
  * `cache_graph` : `True` recommandé (maillage statique)
  * `ckpt_path` : dossier éventuel pour persister les stats

---

### 4.5 Exemples d’usage

**A) Dataset “simple” (un seul `.pkl`)**

```python
import dgl, torch
from torch.utils.data import DataLoader
from python.create_dgl_dataset import TelemacDataset

base = "./data/TetQ2500inter_1min_chunk/TetQ2500inter_1min_base.bin"
pkl  = "./data/TetQ2500inter_1min_chunk/TetQ2500inter_1min_0_0-500.pkl"

ds = TelemacDataset(
    name="TetQ2500inter_1min",
    data_dir=base,
    dynamic_data_file=pkl,
    split="train",
    num_steps=1, stride=1, starting_ts=0,
    normalize=True, cache_graph=True, ckpt_path="./ckpt"
)

dl = DataLoader(ds, batch_size=8, shuffle=True, collate_fn=dgl.batch)
g  = next(iter(dl))
# g.ndata['x'] -> [B*N, 9], g.ndata['y'] -> [B*N, 3], g.edata['x'] -> [B*E, 3]
```

**B) Dataset “séquentiel” (plusieurs `.pkl`)**

```python
pkls = [
  "./data/.../TetQ2500inter_1min_0_0-500.pkl",
  "./data/.../TetQ2500inter_1min_0_500-1000.pkl",
]

ds_seq = TelemacDataset(
    name="TetQ2500inter_1min",
    data_dir=base,
    dynamic_data_files=pkls,
    split="train",
    sequence_length=8, overlap=7,   # stride=1
    normalize=True, cache_graph=True, ckpt_path="./ckpt"
)

seq = ds_seq[0]        # liste de 8 graphes consécutifs
g0  = seq[0]
```

**C) Train / Val / Test cohérents**

```python
ds_train = TelemacDataset(data_dir=base, dynamic_data_files=train_pkls,
                          split="train", sequence_length=1, overlap=0,
                          normalize=True, ckpt_path="./ckpt")
ds_val   = TelemacDataset(data_dir=base, dynamic_data_files=val_pkls,
                          split="val", sequence_length=1, overlap=0,
                          normalize=True, ckpt_path="./ckpt")
ds_test  = TelemacDataset(data_dir=base, dynamic_data_files=test_pkls,
                          split="test", sequence_length=1, overlap=0,
                          normalize=True, ckpt_path="./ckpt")
```

---

### 4.6 Denormalisation (métriques/visualisation)

Si tu veux rapatrier en unités physiques (pour les métriques, plots) :

```python
# y_hat_norm / y_norm : tenseurs normalisés
# stats.target.mu, stats.target.sigma : vecteurs [3] pour (Δh, Δu, Δv)
y_hat = y_hat_norm * stats.target.sigma + stats.target.mu
y     = y_norm     * stats.target.sigma + stats.target.mu
rmse  = ((y_hat - y)**2).mean().sqrt()
```

---

### 4.7 Récap – points clés à retenir

* **Shapes** : `static [N,6]`, `x_t [N,3]`, `y_t [N,3]`, `edata['x'] [E,3]`, `ndata['x']=[N,9]`.
* **Cible** : `y_t = x_{t+1} - x_t` (**différence**, **sans** `/dt`), **0** sur CL.
* **Normalisation** : stats **sur train uniquement**, réutilisées pour val/test.
  One-hot CL → **pas** de normalisation.
* **Splits temporels** : découpe par **blocs de temps**, pas au hasard (évite fuite d’info).
* **`cache_graph=True`** : recommandé (maillage statique).

---
