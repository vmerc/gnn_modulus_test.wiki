
### 4.2 Génération du dataset — *Dataset-Generation*
Crée la page **Dataset-Generation** et **colle le manuel** que nous avons rédigé (version Markdown “formats exacts” avec `_base.bin` + `.pkl`). Tu peux reprendre tel quel le bloc que nous avons produit précédemment.

### 4.3 “API” (manuel)
Crée la page **API** (sans auto-génération, on reste 100% Markdown) :

```markdown
# API — Génération du dataset

## create_dgl_dataset_chunked(...)
Fabrique un dataset DGL à partir de fichiers TELEMAC, en découpant par *chunks*.

**Entrées (listes parallèles)**
- `mesh_list` : chemins `.slf`
- `res_list`  : chemins `.res`
- `cli_list`  : chemins CLI
- `dt_list`   : cadence (note : `y_t = Δ` sans `/dt`)

**Paramètres**
- `data_folder` : dossier de sortie
- `dataset_name`: préfixe
- `chunk_size`  : longueur d’un bloc temporel

**Sorties**
- `{dataset_name}_base.bin` : liste de graphes DGL  
  - `g.ndata['static']` → `[N,6]` (one-hot CL×4, strickler, z)
  - `g.edata['x']` → `[E,3]` (Δx, Δy, ||Δ||)
- `{dataset_name}_{traj}_{start}-{end}.pkl` : liste `[(x_t, y_t)]`  
  - `x_t` → `[N,3] = [h,u,v]` (après CL)
  - `y_t` → `[N,3] = [Δh,Δu,Δv]` (0 sur CL)
