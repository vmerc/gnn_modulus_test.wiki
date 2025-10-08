<h1>Entraînement piloté par un fichier <strong>conf</strong> (Hydra)</h1>
<h2>1) Le fichier YAML — structure et champs importants</h2>
<p>Un exemple représentatif est <code inline="">bin/conf/Config1Group3ShortMultiscale.yaml</code>.<br>
Les clés essentielles qu’on y trouve (valeurs illustratives) :</p>
<pre><code class="language-yaml"># Répertoire de run (Hydra)
hydra:
  job:
    chdir: true
  run:
    dir: ./new_dataset/

# --- Données ---
data_dir: /.../Mesh2_base.bin                 # fichier *_base.bin (graphe statique)
dynamic_dir:
  - /.../Group_3_peak_1000_0_0-80_interpolated.pkl
  - /.../Group_3_peak_1200_0_0-80_interpolated.pkl
  # ... (liste de .pkl sources)

# --- Entraînement ---
batch_size: 1
epochs: 2001
lr: 0.0005
lr_decay_rate: 0.999995                      # décroissance expo par epoch
num_input_features: 9                        # ndata['x'] (6 statiques + 3 dynamiques)
num_output_features: 3                       # cible nodale Δh,Δu,Δv
num_edge_features: 3                         # edata['x'] (dx, dy, ||Δ||)

# --- Modèle / variantes multi-échelles (si utilisé) ---
mp_layers_fine: 1
mp_layers_coarse: 10
mp_layers_trans: 1
do_concat_trick: true
num_processor_checkpoint_segments: 0

# --- Perf / runtime ---
use_apex: true
amp: true
jit: false
num_dataloader_workers: 1
ckpt_path: "/.../new_tests_Group3/config_short_multiscale"

# --- Maillages (si reprojection / multi-échelles) ---
mesh_coarse_path: "/.../Mesh16_corrige.slf"
mesh_fine_path:   "/.../Mesh2_corrige.slf"
coarse_graph_path:"/.../Mesh16_base.bin"
</code></pre>
<ul>
<li>
<p><code inline="">data_dir</code> pointe vers le <strong>graphe statique</strong> <code inline="">*_base.bin</code> (maillage + <code inline="">ndata['static']=[N,6]</code>, <code inline="">edata['x']=[E,3]</code>).</p>
</li>
<li>
<p><code inline="">dynamic_dir</code> liste les <strong>chunks dynamiques</strong> <code inline="">.pkl</code> (chaque fichier contient <code inline="">[(x_t, y_t)]</code> avec <code inline="">x_t=[N,3]</code> et <code inline="">y_t=[N,3]</code>).</p>
</li>
<li>
<p><code inline="">num_input_features=9</code> (6 statiques + 3 dynamiques), <code inline="">num_edge_features=3</code>, <code inline="">num_output_features=3</code> collent au <strong>contrat d’E/S</strong> du modèle et du dataset.</p>
</li>
<li>
<p><code inline="">lr_decay_rate</code> contrôle le <strong>scheduler</strong> (décroissance exponentielle par epoch).</p>
</li>
<li>
<p>Des clés <em>multi-échelles</em> (fine/coarse/trans, chemins de maillages) peuvent servir à des variantes du modèle — elles existent dans certains confs mais ne sont pas forcément consommées par tous les scripts d’entraînement. (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/conf/Config1Group3ShortMultiscale.yaml" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
<hr>
<h2>2) Pipeline d’entraînement (script <code inline="">bin/train_new_datagen.py</code>)</h2>
<p>L’entraînement fait (en substance) :</p>
<ol>
<li>
<p><strong>Datasets &amp; DataLoader</strong></p>
<ul>
<li>
<p>Construction d’un <code inline="">TelemacDataset</code> <strong>séquentiel de longueur 1</strong> (on prend un seul pas <code inline="">t</code> à la fois), à partir de <code inline="">data_dir</code> et de la <strong>liste</strong> <code inline="">dynamic_dir</code>.</p>
</li>
<li>
<p><code inline="">GraphDataLoader</code> (DGL) avec un <code inline="">collate_fn</code> qui batch <strong>par temps</strong> ; ici <code inline="">sequence_length=1</code>, donc on récupère directement <code inline="">batch[0]</code> (un graphe batché).</p>
</li>
<li>
<p>Normalisation activée côté dataset si configuré, conformément aux pages précédentes. (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
</li>
<li>
<p><strong>Modèle (<code inline="">MeshGraphNet</code>)</strong></p>
<ul>
<li>
<p>Instancié avec <code inline="">num_input_features=9</code>, <code inline="">num_edge_features=3</code>, <code inline="">num_output_features=3</code>, et un nombre d’itérations de message passing piloté par la conf (<code inline="">mp_layers</code> ou équivalent selon la variante).</p>
</li>
<li>
<p>Appel <strong>avant</strong> loss :</p>
<pre><code class="language-python">pred = model(g.ndata["x"], g.edata["x"], g)  # -&gt; [N,3]
</code></pre>
</li>
<li>
<p><code inline="">pred</code> doit matcher <code inline="">g.ndata['y']</code> (<code inline="">[N,3] = Δh,Δu,Δv</code>). (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
</li>
<li>
<p><strong>Perte spécifique aux CL (conditions aux limites)</strong><br>
Le script applique une <strong>masque</strong> basé sur les 4 premières colonnes <strong>one-hot CL</strong> (incluses dans <code inline="">ndata['x']</code> côté nœud) :</p>
<ul>
<li>
<p><strong>Exclus</strong> de la perte : nœuds <strong>Q prescrit</strong> (<code inline="">[0,0,1,0]</code>).</p>
</li>
<li>
<p><strong>Cas H prescrit</strong> (<code inline="">[0,1,0,0]</code>) : on <strong>ne pénalise</strong> que les composantes <strong>vitesses</strong> <code inline="">[Δu,Δv]</code> (colonnes 1:3), <strong>pas</strong> <code inline="">Δh</code>.</p>
</li>
<li>
<p><strong>Autres nœuds</strong> (internes, mur/closed, etc.) : on pénalise <strong>toutes</strong> les 3 composantes <code inline="">[Δh,Δu,Δv]</code>.</p>
</li>
<li>
<p>Les deux pertes (cas H-prescrit vs autres) sont <strong>moyennées pondérées</strong> par la proportion de nœuds concernés dans le batch.<br>
<em>(Cela complète la convention de génération : cibles déjà zérotées sur CL, mais ici on spécialise encore la <strong>fonction de perte</strong> selon le type de CL.)</em> (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
<p>Schéma (extrait logique) :</p>
<pre><code class="language-python">one_hot = g.ndata['x'][:, :4]
mask_exclude  = (one_hot == [0,0,1,0]).all(dim=1)     # Q prescrit -&gt; exclu
mask_specific = (one_hot == [0,1,0,0]).all(dim=1)     # H prescrit -&gt; ne pénalise que Δu,Δv
mask_other    = (~mask_exclude) &amp; (~mask_specific)    # reste -&gt; Δh,Δu,Δv
# MSE sur sous-ensembles, puis moyenne pondérée par fractions de nœuds
</code></pre>
</li>
<li>
<p><strong>Optimiseur, AMP et Scheduler</strong></p>
<ul>
<li>
<p>Optimiseur : <code inline="">Adam</code> (ou <code inline="">FusedAdam</code> si Apex dispo).</p>
</li>
<li>
<p><strong>AMP</strong> (mixte précision) activable (<code inline="">amp: true</code>).</p>
</li>
<li>
<p><strong>Scheduler toujours utilisé</strong> : <code inline="">LambdaLR(optimizer, lr_lambda=lambda epoch: lr_decay_rate**epoch)</code><br>
→ décroissance <strong>exponentielle</strong> <code inline="">lr_epoch = lr_0 * (lr_decay_rate)^epoch</code>. (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
</li>
<li>
<p><strong>Boucle d’entraînement</strong></p>
<ul>
<li>
<p>Pour chaque epoch :</p>
<ul>
<li>
<p>pour chaque batch : forward → perte masquée CL → backward (AMP si on) → <code inline="">optimizer.step()</code> → <strong><code inline="">scheduler.step()</code></strong></p>
</li>
<li>
<p>logging périodique de la loss moyenne et <strong>sauvegarde</strong> du checkpoint (état modèle + opti + sched + scaler). (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
</li>
</ul>
</li>
</ol>
<hr>
<h2>3) Correspondances <strong>conf ↔ entraînement</strong></h2>

Clé YAML | Rôle dans l’entraînement
-- | --
data_dir | Chemin du graphe statique *_base.bin lu par TelemacDataset.
dynamic_dir (liste) | Liste des chunks .pkl consommés par TelemacDataset.
batch_size, epochs | Taille de batch DataLoader et nombre d’epochs.
lr, lr_decay_rate | LR initiale et décroissance exponentielle appliquée via LambdaLR.
num_input_features=9 | Dimension attendue de g.ndata['x'] (6 statiques + 3 dynamiques).
num_edge_features=3 | Dimension de g.edata['x'] (dx, dy,
num_output_features=3 | Dimension de la cible et de la sortie du modèle (Δh,Δu,Δv).
mp_layers / *_layers_* | Nombre d’itérations de message passing (selon variante mono/ multi-échelles).
do_concat_trick, …segments | Options d’implémentation interne du modèle (concat résiduelle, checkpointing de segments processeur).
amp, use_apex, jit | Runtime/perf : précision mixte, optimiseur Apex, JIT si pris en charge par le modèle.
num_dataloader_workers | Parallélisme de chargement des batches.
ckpt_path | Dossier de checkpoints (et éventuellement stats normalisation du dataset).
mesh_*, coarse_graph_path | Chemins propres aux variantes multi-maillages / multi-échelles (si activées dans le modèle/script).


<p><em>(Les champs présents dans le YAML mais non consommés par ce script précis sont ignorés ; ils peuvent être utiles à d’autres variantes.)</em> (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/conf/Config1Group3ShortMultiscale.yaml" title="raw.githubusercontent.com">GitHub</a>)</p>
<hr>
<h2>4) Récap — ce qu’il faut retenir</h2>
<ul>
<li>
<p>Le <strong>fichier conf</strong> centralise <strong>chemins</strong>, <strong>dimensions</strong>, <strong>hparams</strong> (LR, scheduler, epochs…) et options modèle/runtime. (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/conf/Config1Group3ShortMultiscale.yaml" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
<li>
<p>L’entraînement charge <code inline="">TelemacDataset</code> (sequence_length=1) et <strong>MeshGraphNet</strong>, applique une <strong>perte MSE</strong> <strong>masquée par type de CL</strong> (Q-prescrit exclu, H-prescrit → pénalise seulement <code inline="">Δu,Δv</code>). (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
<li>
<p>Un <strong>scheduler</strong> exponentiel de LR est <strong>toujours</strong> utilisé (pas d’early stopping ici). (<a href="https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py" title="raw.githubusercontent.com">GitHub</a>)</p>
</li>
</ul>
<hr>
<p><strong>Navigation</strong> — <a href="https://chatgpt.com/c/Home">Home</a> • <a href="https://chatgpt.com/c/Getting-Started">Prise en main</a> • <a href="https://chatgpt.com/c/Dataset-Generation">Dataset-Generation</a> • <a href="https://chatgpt.com/c/Dataset-Generation#4-consommer-les-donn%C3%A9es--telemacdataset-avec-normalisation--splits">TelemacDataset</a> • <a href="https://chatgpt.com/c/CustomMeshGraphNet">CustomMeshGraphNet</a> • <a href="https://chatgpt.com/c/API">API</a></p></body></html>Voici une **page Wiki prête à coller** (par ex. `Training-with-Config`).
Elle commence par le **fichier de configuration YAML** (ex. `bin/conf/Config1Group3ShortMultiscale.yaml`), puis décrit l’**entraînement** tel qu’implémenté dans `bin/train_new_datagen.py`.
*(On suppose que `CustomMeshGraphNet` et `TelemacDataset` ont déjà été présentés.)*

---

[[Home](https://chatgpt.com/c/Home)](Home) • [[Prise en main](https://chatgpt.com/c/Getting-Started)](Getting-Started) • [[Dataset-Generation](https://chatgpt.com/c/Dataset-Generation)](Dataset-Generation) • [[TelemacDataset](https://chatgpt.com/c/Dataset-Generation#4-consommer-les-donn%C3%A9es--telemacdataset-avec-normalisation--splits)](Dataset-Generation#4-consommer-les-données--telemacdataset-avec-normalisation--splits) • [[CustomMeshGraphNet](https://chatgpt.com/c/CustomMeshGraphNet)](CustomMeshGraphNet) • [[API](https://chatgpt.com/c/API)](API)

# Entraînement piloté par un fichier **conf** (Hydra)

## 1) Le fichier YAML — structure et champs importants

Un exemple représentatif est `bin/conf/Config1Group3ShortMultiscale.yaml`.
Les clés essentielles qu’on y trouve (valeurs illustratives) :

```yaml
# Répertoire de run (Hydra)
hydra:
  job:
    chdir: true
  run:
    dir: ./new_dataset/

# --- Données ---
data_dir: /.../Mesh2_base.bin                 # fichier *_base.bin (graphe statique)
dynamic_dir:
  - /.../Group_3_peak_1000_0_0-80_interpolated.pkl
  - /.../Group_3_peak_1200_0_0-80_interpolated.pkl
  # ... (liste de .pkl sources)

# --- Entraînement ---
batch_size: 1
epochs: 2001
lr: 0.0005
lr_decay_rate: 0.999995                      # décroissance expo par epoch
num_input_features: 9                        # ndata['x'] (6 statiques + 3 dynamiques)
num_output_features: 3                       # cible nodale Δh,Δu,Δv
num_edge_features: 3                         # edata['x'] (dx, dy, ||Δ||)

# --- Modèle / variantes multi-échelles (si utilisé) ---
mp_layers_fine: 1
mp_layers_coarse: 10
mp_layers_trans: 1
do_concat_trick: true
num_processor_checkpoint_segments: 0

# --- Perf / runtime ---
use_apex: true
amp: true
jit: false
num_dataloader_workers: 1
ckpt_path: "/.../new_tests_Group3/config_short_multiscale"

# --- Maillages (si reprojection / multi-échelles) ---
mesh_coarse_path: "/.../Mesh16_corrige.slf"
mesh_fine_path:   "/.../Mesh2_corrige.slf"
coarse_graph_path:"/.../Mesh16_base.bin"
```

* `data_dir` pointe vers le **graphe statique** `*_base.bin` (maillage + `ndata['static']=[N,6]`, `edata['x']=[E,3]`).
* `dynamic_dir` liste les **chunks dynamiques** `.pkl` (chaque fichier contient `[(x_t, y_t)]` avec `x_t=[N,3]` et `y_t=[N,3]`).
* `num_input_features=9` (6 statiques + 3 dynamiques), `num_edge_features=3`, `num_output_features=3` collent au **contrat d’E/S** du modèle et du dataset.
* `lr_decay_rate` contrôle le **scheduler** (décroissance exponentielle par epoch).
* Des clés *multi-échelles* (fine/coarse/trans, chemins de maillages) peuvent servir à des variantes du modèle — elles existent dans certains confs mais ne sont pas forcément consommées par tous les scripts d’entraînement. ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/conf/Config1Group3ShortMultiscale.yaml)][1])

---

## 2) Pipeline d’entraînement (script `bin/train_new_datagen.py`)

L’entraînement fait (en substance) :

1. **Datasets & DataLoader**

   * Construction d’un `TelemacDataset` **séquentiel de longueur 1** (on prend un seul pas `t` à la fois), à partir de `data_dir` et de la **liste** `dynamic_dir`.
   * `GraphDataLoader` (DGL) avec un `collate_fn` qui batch **par temps** ; ici `sequence_length=1`, donc on récupère directement `batch[0]` (un graphe batché).
   * Normalisation activée côté dataset si configuré, conformément aux pages précédentes. ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])

2. **Modèle (`MeshGraphNet`)**

   * Instancié avec `num_input_features=9`, `num_edge_features=3`, `num_output_features=3`, et un nombre d’itérations de message passing piloté par la conf (`mp_layers` ou équivalent selon la variante).
   * Appel **avant** loss :

     ```python
     pred = model(g.ndata["x"], g.edata["x"], g)  # -> [N,3]
     ```
   * `pred` doit matcher `g.ndata['y']` (`[N,3] = Δh,Δu,Δv`). ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])

3. **Perte spécifique aux CL (conditions aux limites)**
   Le script applique une **masque** basé sur les 4 premières colonnes **one-hot CL** (incluses dans `ndata['x']` côté nœud) :

   * **Exclus** de la perte : nœuds **Q prescrit** (`[0,0,1,0]`).
   * **Cas H prescrit** (`[0,1,0,0]`) : on **ne pénalise** que les composantes **vitesses** `[Δu,Δv]` (colonnes 1:3), **pas** `Δh`.
   * **Autres nœuds** (internes, mur/closed, etc.) : on pénalise **toutes** les 3 composantes `[Δh,Δu,Δv]`.
   * Les deux pertes (cas H-prescrit vs autres) sont **moyennées pondérées** par la proportion de nœuds concernés dans le batch.
     *(Cela complète la convention de génération : cibles déjà zérotées sur CL, mais ici on spécialise encore la **fonction de perte** selon le type de CL.)* ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])

   Schéma (extrait logique) :

   ```python
   one_hot = g.ndata['x'][:, :4]
   mask_exclude  = (one_hot == [0,0,1,0]).all(dim=1)     # Q prescrit -> exclu
   mask_specific = (one_hot == [0,1,0,0]).all(dim=1)     # H prescrit -> ne pénalise que Δu,Δv
   mask_other    = (~mask_exclude) & (~mask_specific)    # reste -> Δh,Δu,Δv
   # MSE sur sous-ensembles, puis moyenne pondérée par fractions de nœuds
   ```

4. **Optimiseur, AMP et Scheduler**

   * Optimiseur : `Adam` (ou `FusedAdam` si Apex dispo).
   * **AMP** (mixte précision) activable (`amp: true`).
   * **Scheduler toujours utilisé** : `LambdaLR(optimizer, lr_lambda=lambda epoch: lr_decay_rate**epoch)`
     → décroissance **exponentielle** `lr_epoch = lr_0 * (lr_decay_rate)^epoch`. ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])

5. **Boucle d’entraînement**

   * Pour chaque epoch :

     * pour chaque batch : forward → perte masquée CL → backward (AMP si on) → `optimizer.step()` → **`scheduler.step()`**
     * logging périodique de la loss moyenne et **sauvegarde** du checkpoint (état modèle + opti + sched + scaler). ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])

---

## 3) Correspondances **conf ↔ entraînement**

| Clé YAML                       | Rôle dans l’entraînement                                                                                |   |   |   |    |
| ------------------------------ | ------------------------------------------------------------------------------------------------------- | - | - | - | -- |
| `data_dir`                     | Chemin du **graphe statique** `*_base.bin` lu par `TelemacDataset`.                                     |   |   |   |    |
| `dynamic_dir` (liste)          | Liste des **chunks .pkl** consommés par `TelemacDataset`.                                               |   |   |   |    |
| `batch_size`, `epochs`         | Taille de batch DataLoader et nombre d’epochs.                                                          |   |   |   |    |
| `lr`, `lr_decay_rate`          | LR initiale et **décroissance exponentielle** appliquée via `LambdaLR`.                                 |   |   |   |    |
| `num_input_features=9`         | Dimension attendue de `g.ndata['x']` (6 statiques + 3 dynamiques).                                      |   |   |   |    |
| `num_edge_features=3`          | Dimension de `g.edata['x']` (dx, dy,                                                                    |   | Δ |   | ). |
| `num_output_features=3`        | Dimension de la **cible** et de la **sortie** du modèle (`Δh,Δu,Δv`).                                   |   |   |   |    |
| `mp_layers` / `*_layers_*`     | Nombre d’itérations de message passing (selon variante mono/ **multi-échelles**).                       |   |   |   |    |
| `do_concat_trick`, `…segments` | Options d’implémentation interne du modèle (concat résiduelle, checkpointing de segments processeur).   |   |   |   |    |
| `amp`, `use_apex`, `jit`       | Runtime/perf : précision mixte, optimiseur Apex, JIT si pris en charge par le modèle.                   |   |   |   |    |
| `num_dataloader_workers`       | Parallélisme de chargement des batches.                                                                 |   |   |   |    |
| `ckpt_path`                    | Dossier de **checkpoints** (et éventuellement stats normalisation du dataset).                          |   |   |   |    |
| `mesh_*`, `coarse_graph_path`  | Chemins propres aux variantes **multi-maillages / multi-échelles** (si activées dans le modèle/script). |   |   |   |    |

*(Les champs présents dans le YAML mais non consommés par ce script précis sont ignorés ; ils peuvent être utiles à d’autres variantes.)* ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/conf/Config1Group3ShortMultiscale.yaml)][1])

---

## 4) Récap — ce qu’il faut retenir

* Le **fichier conf** centralise **chemins**, **dimensions**, **hparams** (LR, scheduler, epochs…) et options modèle/runtime. ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/conf/Config1Group3ShortMultiscale.yaml)][1])
* L’entraînement charge `TelemacDataset` (sequence_length=1) et **MeshGraphNet**, applique une **perte MSE** **masquée par type de CL** (Q-prescrit exclu, H-prescrit → pénalise seulement `Δu,Δv`). ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])
* Un **scheduler** exponentiel de LR est **toujours** utilisé (pas d’early stopping ici). ([[GitHub](https://github.com/vmerc/gnn_modulus_test/raw/main/bin/train_new_datagen.py)][2])

---