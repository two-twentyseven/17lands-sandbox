# Powered Cube analysis (17Lands)

The notebook and helper code behind my write-up [**17Lands Powered Cube Clustering Analysis**](https://two-twentyseven.github.io/files/powered-cube-analysis.pdf).

In November 2025, 17Lands (a community tracker for MTG Arena drafts) released the first public Vintage Cube dataset big enough for real statistical conclusions: 266,117 games, one per row. I used it to find the archetypes people actually draft, how often each one wins, and which cards pull their weight inside a deck.

## What's in it

- **Archetypes.** Each deck becomes a TF-IDF weighted card vector, k-means splits them into 40 clusters, and I merged those by hand into named archetypes (Boros, Reanimator, Azorius Control, Channel Sneak, artifact decks and more), with win rates per archetype.
- **Card synergy.** A Jaccard co-occurrence matrix shows which cards get played together. Comparing a card's win rate with and without its usual partners gives a synergy score, with a floor and ceiling for each card.
- **Predicting wins.** Baselines (global mean, archetype mean) against linear and ridge regression, random forest and XGBoost on deck contents, scored by MAE.

The write-up has the findings; this repo is the working code.

## Files

| File | What it does |
| --- | --- |
| `test.ipynb` | The full analysis, top to bottom |
| `utility.py` | Deck matrix, clustering, synergy scores, plots and model evaluation |

## Run it

Download the Powered Cube premier draft game data (the "Cube - Powered" PremierDraft file) from 17Lands' public datasets into this folder, then:

```bash
pip install pandas numpy scipy scikit-learn hdbscan xgboost plotly seaborn matplotlib
jupyter notebook test.ipynb
```
