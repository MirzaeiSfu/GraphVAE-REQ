# How the IMDB_HETERO dataset is built

IMDB_HETERO is a set of 574 small graphs with typed nodes (movie, director, actor), built for graph generation. We made it ourselves from the IMDB data that HGEN uses (Ling, Yang and Zhao, *Deep Generation of Heterogeneous Networks*, ICDM 2021). HGEN generates one large graph; cutting that graph into many small graphs is our own step. So this is a new dataset derived from IMDB, not "the HGEN dataset".

Everything lives in `/local-scratch/localhome/mirzaei/IMDB_HETERO_20261213/` on cs-cl-17:

- `raw/` holds the source data;
- `scripts/` holds the build code;
- `out/IMDB_HETERO/` holds the outputs.

## 1. Source data

- **File:** `raw/movie_metadata.csv`, the Kaggle "IMDB 5000 Movie Dataset".
- **Size:** 5,043 rows, 4,919 distinct movies.
- **Where it came from:** downloaded from the MAGNN repository (`cynricfu/MAGNN/data/raw/IMDB/movie_metadata.csv`). HGEN's `data_helper.py` reads the same file.
- **SHA-256:** `74e4a9af314eea255147a6d48a5678ad7d0be3cb8ba3fdb819ef6edddb36e2ca`.
- **Licence:** not checked yet. Check the Kaggle licence before publishing the processed files.

## 2. Building the graphs

Run `scripts/build_imdb_hetero.py` with its default settings.

```mermaid
flowchart LR
    A["movie_metadata.csv<br/>4,919 movies"] -->|"drop duplicates<br/>keep score ≥ 7.5"| B["860 movies"]
    B -->|"link movies to<br/>director + 3 actors"| C["One large graph<br/>3,168 nodes, 3,363 edges"]
    C -->|"radius-3 neighbourhood<br/>of each movie"| D["860 small graphs"]
    D -->|"keep 10–100 nodes"| E["IMDB_HETERO<br/>574 graphs"]
```

Every edge joins a movie to a person:

```mermaid
flowchart LR
    D(("Director<br/>type 1")) ---|"edge type 0"| M(("Movie<br/>type 0"))
    M ---|"edge type 1"| A(("Actor<br/>type 2"))
```

A radius-3 neighbourhood grows like this. Each step adds the nodes one edge further from the centre movie:

```mermaid
flowchart LR
    M0(("Centre<br/>movie")) --> P1["Its director<br/>and 3 actors"]
    P1 --> M2["Their other<br/>movies"]
    M2 --> P3["Those movies'<br/>directors and actors"]
```

1. **Filter movies.** Drop duplicate rows (same `movie_imdb_link`) and keep movies with `imdb_score >= 7.5`, the same filter HGEN uses. This leaves 860 movies.
2. **Build one large graph.**
   - Node types: **0 = Movie, 1 = Director, 2 = Actor**. Actors are each movie's first three listed actors.
   - Edges: Movie–Director and Movie–Actor. This is the standard HAN/MAGNN IMDB schema.
   - A person is one node, identified by name, so someone who appears in several movies links them together.
   - Result: 3,168 nodes (860 movies, 495 directors, 1,813 actors), 3,363 edges and 198 connected components.
3. **Cut it into small graphs.**
   - For each movie, take its **radius-3 neighbourhood**: the movie, its director and actors, their other movies, and those movies' directors and actors.
   - Keep the neighbourhoods with **10 to 100 nodes**. That gives **574 graphs**.
4. **Labels.**
   - Each node's label is its type.
   - Each edge's type (0 = Movie–Director, 1 = Movie–Actor) is stored, but it follows from the two node types, so it is not used as a separate feature.

`scripts/verify_formats.py` re-reads the exported files and checks that they match the pickled graphs (they do).

### Node and edge features

**Node features.** Each node carries three attributes, but only the type is a feature the models see:

| Attribute | Values | Used as a feature? |
|---|---|---|
| `node_type` | 0 = Movie, 1 = Director, 2 = Actor | **Yes — the only node feature.** One categorical value with 3 categories. |
| `name` | Movie title or person's name, e.g. `It Happened One Night`, `Claudette Colbert` | No. Kept for reference only. |
| `key` | Unique ID, e.g. `M:<imdb link>`, `D:Frank Capra`, `A:Alan Hale` | No. Identifies the same movie or person across graphs. |

In GraphVAE the type is passed as `node_feature` = `node_type` + 1, so **1 = Movie, 2 = Director, 3 = Actor**, and is one-hot encoded to a 3-dimensional vector per node. Counts over the whole dataset: 5,103 Movie, 3,311 Director, 11,160 Actor.

**Edge features.** None are used.

| Attribute | Values | Used as a feature? |
|---|---|---|
| `edge_type` | 0 = Movie–Director, 1 = Movie–Actor | **No.** Stored in the files, but it is fully determined by the two endpoint types, so it carries no extra information. |

Every edge joins a movie to a person, so an edge touching a director is always type 0 and one touching an actor is always type 1. GraphVAE therefore trains with node features only and no edge-feature decoder. Counts over the whole dataset: 5,014 Movie–Director and 15,309 Movie–Actor.

**Graph-level attributes.** `center_imdb_link` and `center_title` record which movie the graph was built around. There are no graph classes, so every graph label is 0.

### How each ego graph is computed

All of this is in `scripts/build_imdb_hetero.py`; the command is

```
python -I build_imdb_hetero.py raw/movie_metadata.csv out/IMDB_HETERO --score 7.5 --radius 3 --min 10 --max 100
```

**Step A: the large graph.** One `networkx.Graph` (undirected) is built from the filtered rows, in order of `movie_imdb_link`:

- **Node IDs.**
  - Every movie becomes a node with ID `("M", movie_imdb_link)`.
  - Its director becomes `("D", director_name)`.
  - Each of `actor_1_name`, `actor_2_name` and `actor_3_name` becomes `("A", actor_name)`.
  - Because IDs are built from names, a person who appears in several movies is **one shared node**. That sharing is what links movies together.
  - A person who is both a director and an actor gets two separate nodes, one `D` and one `A`.
- **Missing values.** An empty director or actor field adds no node or edge.
- **Edges.** Movie–Director and Movie–Actor only, with no person–person or movie–movie edges, so the graph is bipartite: movies on one side, people on the other.

**Step B: one ego graph per movie.** For every movie node, sorted by ID:

1. **Take its neighbourhood.**
   - Call `networkx.ego_graph(big, movie, radius=3)`.
   - This returns every node within 3 edges of the centre movie, plus **all** edges of the large graph between those nodes (the induced subgraph).
   - Because the graph alternates movie, person, movie, person, the 3 steps are:

   | Distance from centre | Node type | Which nodes |
   |---|---|---|
   | 0 | Movie | the centre movie |
   | 1 | People | its director and 3 actors |
   | 2 | Movies | the other movies those people worked on |
   | 3 | People | the directors and actors of those movies |

   - Edges from distance-3 people to movies further out (distance 4) are not included, because those movies are outside the radius.
2. **Filter by size.**
   - Keep the graph only if it has **10 to 100 nodes**.
   - Smaller ones are usually isolated movies whose people made no other well-rated film.
   - Larger ones come from prolific actors or directors who connect to many movies.
   - 860 neighbourhoods go in and 574 come out.
3. **Number the nodes deterministically.**
   - The centre movie gets ID 0.
   - The rest are sorted by distance from the centre (breadth-first), with ties broken by node ID.
   - So rebuilding always gives exactly the same graphs, with the same node order.
4. **Copy the attributes.**
   - Each node gets `node_type`, `name` and `key` (e.g. `A:Alan Hale`).
   - Each edge gets `edge_type` (0 = Movie–Director, 1 = Movie–Actor).
   - The graph gets `center_imdb_link` and `center_title`.

**Why a radius of 3.**

- **Radius 1** gives a star: one movie and its 4 people. Every graph would look nearly the same.
- **Radius 2** adds other movies but none of their people, so those movies hang as leaves.
- **Radius 3** is the smallest radius at which the movies a person connects to also bring their own director and actors. That gives the graphs real structure: shared people, cycles, and paths through several movies.

The `--radius` and `--score` options make other versions. For example, `--score 0 --radius 2` gives 3,885 graphs.

## 3. Output files (`out/IMDB_HETERO/`)

| File | Contents |
|---|---|
| `IMDB_HETERO_graphs.pkl` | List of networkx graphs. Node attributes: `node_type`, `name`, `key`. Edge attribute: `edge_type`. Graph attributes: `center_imdb_link`, `center_title`. Node 0 is the centre movie; the rest follow in breadth-first order. |
| `IMDB_HETERO_{A,graph_indicator,node_labels,edge_labels,graph_labels}.txt` | TU-dataset format. Graph labels are all 0, since there are no graph classes. |
| `IMDB_HETERO.txt` | GIN text format, the format DGL's GINDataset reads for PTC and MUTAG. Each node's tag is its type. |
| `IMDB_HETERO_stats.json` | The build settings and statistics. |

## 4. What the graphs look like

Three real graphs from the dataset, chosen at the 10th, 50th and 90th percentile of size. The large circle with a black outline is the centre movie each graph was built around. People shared between movies are what link the movies together.

![Three example IMDB_HETERO graphs](imdb_hetero_figures/example_graphs.png)

## 5. Statistics

![Graph size distribution and node-type counts](imdb_hetero_figures/statistics.png)

- **Nodes per graph:** mean 34.1, median 25.5, min 11, max 99.
- **Edges per graph:** mean 35.4, min 11, max 112.
- **Nodes over all graphs:** 5,103 movies, 3,311 directors, 11,160 actors.
- **Edges over all graphs:** 5,014 Movie–Director, 15,309 Movie–Actor.
- **Shape:** every graph is connected and bipartite; every edge joins a movie to a person.
- **For scale:** PTC has 344 graphs of about 26 nodes, and MUTAG has 188 graphs of about 18 nodes.

## 6. Use in GraphVAE-REQ

- **Data loading.**
  - With `--dataset IMDB_HETERO`, `data.py` reads `data_raw/IMDB_HETERO/IMDB_HETERO_graphs.pkl`.
  - Node feature: one categorical value, `node_feature` = type + 1 (1 Movie, 2 Director, 3 Actor). There are no edge features.
- **Training settings.**
  - `main.py` treats IMDB_HETERO like PTC: same `step_num` and alphas, the `gin-node-label-v2` feature schema, and a maximum graph size of 99.
- **Split.**
  - The standard 70/10/20 train/validation/test split with seed 123, which gives **116 test graphs**.
- **FactorBase rules** (MySQL on cs-cl-17):
  - `factorbase_motif_pipeline/to_db_imdb_hetero.py` writes the graphs into the database `imdb_hetero_undir_feat`: 19,574 nodes and 40,646 edge rows, with each edge stored in both directions.
  - A copy, `imdb_hetero_multi`, was run through the transitive FactorBase jar. It produces the same rule shape as `ptc_multi`: 3 variables, 2 hops.
  - The resulting motif cache is `runs/motif_cache/imdb_hetero_multi.pkl`.
- **Check:** motif counts on the real data match FactorBase's `local_mult` counts.
- **Configs:**
  - `configs/imdb_hetero/graphvae_rg_seed_{0,1,2}.yaml`: GraphVAE + rules, PTC hyperparameters, padded-node fix on.
  - `configs/imdb_hetero/graphvae_seed_{0,1,2}.yaml`: plain GraphVAE.

## 7. Things to know

- **It does not reproduce HGEN's exact graph.** HGEN reports 1,653 nodes and 4,267 edges for IMDB with score ≥ 7.5. No construction from this file reproduces that: we tried the first actor only, the first three actors, and with and without HGEN's extra Actor–Director edges.
- **Genre is not used.** A few genre nodes would link to hundreds of movies and make every neighbourhood huge. Genre could be added later as a movie attribute.
- **Graphs overlap.**
  - Neighbourhoods of nearby movies share nodes: a node appears in 8.9 graphs on average and in at most 110.
  - So a random train/test split puts the same people and movies in both training and test graphs. This is also true of other ego-network datasets such as GraphRNN's Ego and IMDB-BINARY.
  - Only node types are features, not identities.
- **Look-alike graphs are kept.**
  - Only 376 of the 574 graphs are distinct when compared by their structure plus node types (Weisfeiler–Lehman hash).
  - The largest group of look-alikes has 19 graphs, mostly small common shapes.
  - They are kept so the dataset reflects how often each shape occurs.
- **A larger version is possible.** Without the score filter (all 4,919 movies) and with radius 2, you get 3,885 graphs of 10 to 100 nodes (mean 30.9). Build it with `--score 0 --radius 2 --name IMDB_HETERO_ALL`.
- **Not done yet:** exporting the dataset in DeFoG's data format.
