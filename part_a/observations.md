# Part A: RAG Pipeline and Retrieval Improvement

## Baseline
- Loaded 7 café text documents.
- Generated 384-dimensional embeddings using intfloat/multilingual-e5-small.
- Stored documents in ChromaDB.
- Tested semantic similarity search and cosine distance.

## Retrieval Improvement: Document Chunking
- Split the original documents into smaller paragraph-based chunks.
- Created 28 searchable chunks from 7 source documents.
- Preserved source filenames and chunk indices as metadata.
- Compared the top 3 retrieval results against whole-document retrieval.

## Five Test Questions and Observations

1. Friday closing time:
   The hours document appeared in the improved top 3, ranked second.
   The staff handbook ranked first, showing that related operational information can also be retrieved.

2. Oat milk availability:
   allergens.txt chunk 1 ranked first with distance 0.1221.
   This contained the direct information about oat milk availability.

3. Caffeine-free drinks:
   menu_drinks.txt chunk 2 ranked first, containing the tea and other drinks section.

4. Dairy-free food:
   allergens.txt chunk 1 ranked first with distance 0.1117.
   The retrieved section contained relevant dietary information.

5. Dog policy:
   faq.txt chunk 2 ranked first, containing the animal policy.

## Comparison and Conclusion

The baseline stored 7 whole documents, while the improved
implementation stored 28 smaller chunks.

Chunking provided more focused retrieval for several questions,
particularly dietary and menu questions. However, it did not
improve every ranking. For example, the staff handbook ranked
above the opening-hours document for the Friday closing question.

This demonstrates that chunking can improve retrieval relevance,
but chunk size, overlap, and semantic similarity still influence
the results.
