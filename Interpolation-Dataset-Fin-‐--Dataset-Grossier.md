# Interpolation **fine → grossière** (création de datasets d’entraînement)

## 1) À quoi servent les fonctions 

> Fichier : `bin/create_interpolate_dataset.py`

* **load_source_base(path)**
  Lit le graphe DGL **source** (`*_base.bin`) : coords, arêtes (bidirectionnelles), `edata['x']=[dx,dy,‖Δ‖]`, `ndata['static']=[one-hot CL×4, strickler, z]`.

* **load_source_chunks(globs)**
  Charge les chunks **dynamiques** `.pkl` source → listes de `(x_t, y_t)` avec `x_t=[h,u,v]`, `y_t=x_{t+1}-x_t`.

* **build_target_graph(target_slf, target_cli)**
  Construit le **graphe cible** (nouveau `*_base.bin`) à partir du SLF/CLI **cible** (nodes, triangles, arêtes, features statiques).

* **spatial_index(source_mesh)**
  Prépare un index (grille/k-d tree/BVH) pour retrouver **rapidement** le triangle source contenant un point cible.

* **interpolate_to_target(x_t_src, index)**
  Interpole chaque champ nodal (`h,u,v`) **du maillage source → maillage cible** (P1 / bilinéaire barycentrique). Fallback hors-domaine : `nearest`/`idw`.

* **recompute_targets(x_seq_tgt)**
  Recalcule `y'_t = x'_{t+1} - x'_t` et **applique les CL cibles** (zéro sur cibles aux nœuds H/Q/closed).

* **save_target_dataset(target_base, chunks_out)**
  Écrit `target_base.bin` (une fois) + les nouveaux chunks `.pkl` (listes `(x'_t, y'_t)`).

---

## 2) Cas d’usage (thèse) + “high-accuracy labels”

* **Contexte thèse** : pour mieux capter le débordement principal, on restreint la fenêtre temporelle autour du **pic de crue** (ex. 31 pas × 30 min), puis on **entraîne sur des maillages grossiers** (×2, ×4, ×8, ×16).
* **High-accuracy labels** (Fortunato et al., 2022) : on utilise des **résultats haute résolution** comme labels et on les **projette** sur les maillages **plus grossiers** où l’on entraîne.
  → Entraînement **stable** et efficace, tout en conservant des cibles de **haute qualité**.

---

## 3) Algorithme (résumé)

1. Lire **maillage source** (graph + chunks) et **maillage cible** (SLF/CLI).
2. Construire un **index spatial** sur le mesh source.
3. Pour chaque **nœud cible** et chaque **temps** `t` :

   * localiser le **triangle source** porteur,
   * calculer les **poids barycentriques** `(w_i,w_j,w_k)`,
   * interpoler `h'_t, u'_t, v'_t = Σ w_* · (h_t, u_t, v_t)` (fallback `nearest` si hors-domaine).
4. Recomposer `y'_t = x'_{t+1} - x'_t` et **zéroter** les cibles aux **CL cibles**.
5. **Découper** en chunks et **sauver** : `target_base.bin` + `target_*.pkl`.

> Remarque : P1/bilin. **lisse légèrement** (utile contre l’aliasing pour des champs de crue dominés par les basses fréquences) — pas de filtre additionnel requis dans notre cas.

---

## 4) Exemple d’utilisation

```bash
python bin/create_interpolate_dataset.py \
  --src-base   ./data/fine/fine_base.bin \
  --src-chunks "./data/fine/*.pkl" \
  --tgt-slf    ./meshes/coarse_x4.slf \
  --tgt-cli    ./meshes/coarse_x4_cli \
  --out-dir    ./data/coarse_x4 \
  --dataset-name coarse_x4 \
  --chunk-size 500 \
  --outside-mode nearest
```

Puis entraînement (mêmes E/S que d’habitude) :

```yaml
# bin/conf/Config_coarse_x4.yaml
data_dir:     ./data/coarse_x4/coarse_x4_base.bin
dynamic_dir:  [ ./data/coarse_x4/coarse_x4_*.pkl ]
num_input_features: 9   # [CL×4, K, z] + [h,u,v]
num_edge_features:  3   # [dx, dy, ||Δ||]
num_output_features: 3  # [Δh, Δu, Δv]
```

---

**TL;DR** : on **projette** des labels **fins** sur des maillages **grossiers** (P1/bilin.), on **recrée** un dataset DGL compatible (`base.bin` + `.pkl`), puis on **entraîne** un modèle par résolution — en profitant de **labels haute précision** sur un graphe plus léger.
