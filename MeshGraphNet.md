# `python/CustomMeshGraphNet.py` — définition et fonctionnement

## Où est défini le modèle ?

* **Fichier** : `python/CustomMeshGraphNet.py`
* **Objet principal** : une classe de type `CustomMeshGraphNet` qui implémente un **MeshGraphNet** pour les graphes TELEMAC.
* **Contrat d’E/S aligné sur le dataset** :

  * Entrée **nœud** : `g.ndata['x']` de shape **`[N, 9]`** = `[one-hot CL×4, strickler, z] + [h, u, v]`
  * Entrée **arête** : `g.edata['x']` de shape **`[E, 3]`** = `[dx, dy, ||Δ||]`
  * **Sortie** : prédiction nodale **`[N, 3]`** = `[Δh, Δu, Δv]` (différence, **pas** un `/dt`)

---

## Quelle architecture ? (MGN en bref)

Le modèle suit le schéma **encode → process → decode** de **MeshGraphNets** :

1. **Encoders** : projettent les features nœuds/arêtes dans un espace latent (MLP).
2. **Processor** : K blocs de **message passing** (résiduels) échangent l’info le long des arêtes.
3. **Decoder** : régresse la cible nodale (ici `Δh,Δu,Δv`).
   Cette architecture a été introduite pour apprendre des **simulations sur maillages irréguliers** et **généraliser** entre résolutions/maillages. ([[arXiv](https://arxiv.org/abs/2010.03409?utm_source=chatgpt.com)][1])

Le **tutoriel PhysicsNeMo** décrit les variantes pratiques (normalisations, optimisations) pour les modèles de type MeshGraphNet dans des pipelines de physique-ML. ([[NVIDIA Docs](https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html?utm_source=chatgpt.com)][2])

---

## Détail des composants 

### 1) Encoders

* **NodeEncoder** : MLP qui prend **`[N,9]`** et renvoie des embeddings **`[N,H]`**.
* **EdgeEncoder** : MLP qui prend **`[E,3]`** et renvoie des embeddings **`[E,H]`**.

> Ici, les 6 features **statiques** (one-hot CL×4, strickler, z) sont concaténées aux 3 **dynamiques** `[h,u,v]` avant encodage, de sorte que la physique locale (z, rugosité, type de frontière) influence le message passing.

### 2) Processor = K blocs de message passing résiduel

Pour chaque bloc (itération 1…K) :

1. **Message sur chaque arête** `(u→v)`

   * construit un message à partir de l’embed du **source `u`**, du **target `v`** (optionnel) et de l’embed **arête**
   * la forme standard MGN concatène `[h_u, h_v, e_{u,v}]` puis applique un MLP

2. **Agrégation vers le nœud**

   * agrégation **sum** (classique en MGN) sur les messages entrants

3. **Mise à jour nodale**

   * MLP sur `h_v || agg` puis **skip-connection** (résiduel)
   * **LayerNorm**/normalisation pour contenir l’oversmoothing

Ce coeur “MPNN résiduel” est la signature de MeshGraphNets. ([[arXiv](https://arxiv.org/abs/2010.03409?utm_source=chatgpt.com)][1])

### 3) Decoder

* **NodeDecoder** : MLP **`[H] → [3]`** qui prédit `ŷ = [Δh,Δu,Δv]` au niveau des nœuds.

---

## `forward` (logique d’appel)

Pseudo-code :

```python
def forward(self, g, x_node, x_edge):
    # Encodage
    h_n = self.node_encoder(x_node)   # [N,H]
    h_e = self.edge_encoder(x_edge)   # [E,H]

    # K étapes de message passing
    for _ in range(self.n_layers):
        # message sur arêtes: m_e = MLP( concat(h_src, h_dst, h_e) )
        g.ndata['h'] = h_n
        g.edata['he'] = h_e
        g.apply_edges(self.edge_message_fn)     # calcule m_e à partir des embeddings
        g.update_all(fn.copy_e('m', 'm'), fn.sum('m', 'agg'))  # sum des messages entrants
        h_n = self.node_update_fn(h_n, g.ndata['agg'])         # MLP + résiduel + (norm)

    # Décodage nodal
    y_hat = self.node_decoder(h_n)  # [N,3] -> Δh, Δu, Δv
    return y_hat
```

* **Entrée** : le DGLGraph **batché** ou non (les dims `N`/`E` s’additionnent si batch).
* **Sortie** : `y_hat` a la **même shape** que `g.ndata['y']` construit par `TelemacDataset`.



## Références (pour approfondir)

* **MeshGraphNets (Pfaff et al., ICLR 2021)** — architecture MGN, encode–process–decode, preuves de transférrabilité inter-maillages. ([[arXiv](https://arxiv.org/abs/2010.03409?utm_source=chatgpt.com)][1])
* **PhysicsNeMo / NVIDIA Modulus** — tutoriel “MeshGraphNet: A Practical User Tutorial” et bonnes pratiques d’entraînement pour modèles de simulation. ([[NVIDIA Docs](https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html?utm_source=chatgpt.com)][2])

---

**Navigation** — [[Home](https://chatgpt.com/c/Home)](Home) • [[Prise en main](https://chatgpt.com/c/Getting-Started)](Getting-Started) • [[Dataset-Generation](https://chatgpt.com/c/Dataset-Generation)](Dataset-Generation) • [[TelemacDataset](https://chatgpt.com/c/Dataset-Generation#4-consommer-les-donn%C3%A9es--telemacdataset-avec-normalisation--splits)](Dataset-Generation#4-consommer-les-données--telemacdataset-avec-normalisation--splits) • [[API](https://chatgpt.com/c/API)](API)

[1]: https://arxiv.org/abs/2010.03409?utm_source=chatgpt.com "Learning Mesh-Based Simulation with Graph Networks"
[2]: https://docs.nvidia.com/physicsnemo/latest/user-guide/model_architecture/meshgraphnet.html?utm_source=chatgpt.com "MeshGraphNet: A Practical User Tutorial"