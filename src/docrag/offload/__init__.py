"""GPU offload of the embeddings: ``docrag embed-export`` -> Kaggle notebook -> ``docrag
embed-import`` (PROGRESS.md D37). The vectors land in the same content cache the local indexer
reads, so ``docrag index --all-arms`` then only writes the indexes."""
