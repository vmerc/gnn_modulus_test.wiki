
# Génération d’un dataset DGL à partir de fichiers TELEMAC (SLF/CLI/RES)


## 1) Entrées attendues

Les entrées se passent à la fabrique `create_dgl_dataset_chunked` sous forme de **listes parallèles** de même longueur :

* **Maillage** (`.slf`) : géométrie statique (coordonnées des nœuds, triangulation).
* **Résultats** (`.res`) : variables nodales au cours du temps.
* **Conditions aux limites** (`cli`) : répertoire/fichier CL (types de nœuds, masques).
* **Cadence temporelle** (`dt_list`) : une valeur par simulation.
  *Note : la cible n’est **pas** divisée par `dt` dans l’implémentation actuelle.*

**Exemple d’appel** (extrait/adapté de `bin/create_dataset.py`) :

```python
from python.create_dgl_dataset import create_dgl_dataset_chunked

mesh_list = ['/projets/aniti-daml/vmercier/simu_valentin/maillage_3.slf']
res_list  = ['/projets/aniti-daml/vmercier/simu_valentin/TetQ2500_intermediaire_bdd.res']
cli_list  = ['/projets/aniti-daml/vmercier/simu_valentin/cli']
dt_list   = [1]  # cadence; non utilisée pour diviser la cible

data_folder  = './data/TetQ2500inter_1min_chunk'
dataset_name = 'TetQ2500inter_1min'

create_dgl_dataset_chunked(
    mesh_list, res_list, cli_list, dt_list,
    data_folder, dataset_name,
    chunk_size=500
)
```

---

## 2) Ce que fait la fabrique `create_dgl_dataset_chunked`

Pour **chaque** simulation (même index dans les listes) :

### 2.1 Lecture TELEMAC

* `TelemacFile(res_path, bnd_file=cli_path)` pour lire **résultats** & **CL**.
* `TelemacFile(mesh_path)` pour lire le **maillage** statique.

### 2.2 Construction du graphe DGL (statique)

**Topologie (arêtes)**

* Arêtes construites à partir de la triangulation (`tri`) puis **dupliquées** dans les deux sens *(u->v et v->u)* → graphe orienté bidirectionnel (utile pour le message passing).

**Features d’arête**

* `g.edata['x']` de shape **`[E, 3]`** (`float32`) : `concat([dx, dy, norm(Δ)])` pour chaque arête.

**Features nodales statiques**

* `g.ndata['static']` de shape **`[N, 6]`** (`float32`) :

  * **one-hot CL (4 dim)** selon le type de nœud :

    * `[1,0,0,0]` normal (par défaut)
    * `[0,1,0,0]` *Prescribed H*
    * `[0,0,1,0]` *Prescribed Q*
    * `[0,0,0,1]` mur / *closed*
  * **strickler** (1 dim)
  * **z** altitude (1 dim)

### 2.3 Préparation des données dynamiques (par pas de temps)

**Entrées dynamiques `x_t`**

* `x_t = [h, u, v]` de shape **`[N, 3]`** (`float32`), pour chaque pas `t`.

**Imposition CL sur les entrées** (`put_boundary_infos`)

* Nœuds **Q prescrit** : copie de `[h,u,v]` de `t+1` -> `t`.
* Nœuds **H prescrit** : copie de `[h]` de `t+1` -> `t`.

**Cible `y_t` (différence brute)**

* `y_t = x_{t+1} − x_t` de shape **`[N, 3]`** (`float32`), colonnes : `[Δh, Δu, Δv]`.
* **Sans division par `dt`** dans le code actuel.
* CL sur cibles : `put_boundary_infos_on_changes` met **0** sur les nœuds à CL.

### 2.4 Découpage temporel en *chunks* & sauvegarde

Pour `chunk_size = C`, on parcourt les temps par blocs contigus `[start_ts, end_ts)` où `end_ts = min(start_ts + C, T-1)`.
Pour chaque bloc, on empile la séquence `[(x_t, y_t)]_{t=start_ts}^{end_ts-1}` dans une **liste Python**, puis on sérialise en **pickle**.

**Fichiers produits (formats exacts)**

* **Graphes de base (statique)**

  * `"{data_folder}/{dataset_name}_base.bin"`
  * Contenu : **liste** de graphes DGL (un par trajectoire) via `dgl.save_graphs`.
  * Shapes garanties :

    * `g.ndata['static']` → **`[N, 6]`**
    * `g.edata['x']` → **`[E, 3]`**

* **Chunks dynamiques (pickle)**

  * `"{data_folder}/{dataset_name}_{traj}_{start_ts}-{end_ts}.pkl"`
  * Contenu : **liste** de tuples `(x_t, y_t)` de longueur `(end_ts − start_ts)`

    * `x_t` → **`[N, 3]`** (`float32`)
    * `y_t` → **`[N, 3]`** (`float32`, **différence**, pas `/dt`, **zéroté** sur CL)

**Remarques importantes**

* Arêtes **bidirectionnelles** (dupliquées) pour le message passing.
* `y_t` est une **différence** (pas un taux).
* CL appliquées : entrées corrigées à `t` depuis `t+1`, cibles nullées sur CL.

---

## 3) Exemple — Génération

```python
from python.create_dgl_dataset import create_dgl_dataset_chunked

mesh_list = ['/projets/aniti-daml/vmercier/simu_valentin/maillage_3.slf']
res_list  = ['/projets/aniti-daml/vmercier/simu_valentin/TetQ2500_intermediaire_bdd.res']
cli_list  = ['/projets/aniti-daml/vmercier/simu_valentin/cli']
dt_list   = [1]

data_folder  = './data/TetQ2500inter_1min_chunk'
dataset_name = 'TetQ2500inter_1min'

create_dgl_dataset_chunked(
    mesh_list, res_list, cli_list, dt_list,
    data_folder, dataset_name,
    chunk_size=500
)

# Fichiers attendus (exemples) :
# ./data/TetQ2500inter_1min_chunk/TetQ2500inter_1min_base.bin
# ./data/TetQ2500inter_1min_chunk/TetQ2500inter_1min_0_0-500.pkl
# ./data/TetQ2500inter_1min_chunk/TetQ2500inter_1min_0_500-1000.pkl
# ...
```

---

[[Home](https://chatgpt.com/c/Home)](Home) • [[Prise en main](https://chatgpt.com/c/Getting-Started)](Getting-Started) • [[API](https://chatgpt.com/c/API)](API)
