# Automatic recognition of related chess studies

Code for the master's thesis *Avtomatsko prepoznavanje sorodnih šahovskih študij*
(Jernej Ulčakar, Faculty of Computer and Information Science, University of Ljubljana, 2026;
supervisor Matej Guid).

For a given endgame study, the web application retrieves related studies from the
Harold van der Heijden Endgame Study Database VI (HHdbVI) and shows why each candidate
is similar to the query.

- Every line of the variation tree (main line and every variation) is one document, so
  a variation of one study can match the main line of another.
- Candidates are retrieved with BM25 over static (initial position) and dynamic (course of
  the solution) tokens, then re-ranked with four similarity measures or with a model learned
  by argument-based machine learning (ABML).
- The query is also searched in mirrored orientations (left-right and colour-swapped).

## Data

The database is **not** included. HHdbVI is a licensed product; obtain your own copy from
Harold van der Heijden. Nothing derived from it (caches, the Lucene index, exports) is in
this repository.

## Requirements

- Python 3.11+
- Java 21+ and **PyLucene 10.0.0**, built from source with JCC
  (https://lucene.apache.org/pylucene/install.html)
- the Python packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Running

1. **Build the document cache.** Open `main.ipynb`, set the path to your `HHdbVI.pgn` and run
   the cache cell. It writes `chess_docs_cache_<name>.pkl`.
2. **Build the index.**
   ```bash
   python pylucene_main.py --cache chess_docs_cache_<name>.pkl --index-dir chess_index/<name>
   ```
3. **Check the ABML model.**
   ```bash
   cd abml_model
   python napovednik_abcn2.py abcn2_model_iter10.json abcn2_model_iter10_test_zunanji.json
   cd ..
   python test_abml_rerank.py chess_docs_cache_<name>.pkl
   ```
4. **Start the application.**
   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```
   Then open http://127.0.0.1:8000. `/api/health` reports the application version, a
   fingerprint of the code and the index.

## Layout

| Path | Contents |
|---|---|
| `main.ipynb` | encoding of studies: static and dynamic tokens, line roles, features |
| `pylucene_main.py` | indexing and BM25 retrieval, similarity measures, profiles |
| `app.py`, `static/` | FastAPI application and web interface |
| `abml_rerank.py`, `abml_model/` | ABML model (ABCN2 rules and concepts) used for re-ranking |
| `razlicica.py` | version fingerprint of code and index |
| `zaklenjena.py` | blind labelling of the locked test set |
| `meritve/` | scripts that reproduce the measurements in the thesis |

## Licence

GNU General Public License v3.0 or later, see `LICENSE`.

## Citation

> J. Ulčakar. *Avtomatsko prepoznavanje sorodnih šahovskih študij*. Master's thesis,
> University of Ljubljana, Faculty of Computer and Information Science, 2026.
