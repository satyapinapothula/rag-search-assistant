# Generative AI Fundamentals

## What is Generative AI
Generative AI refers to a class of artificial intelligence systems capable of producing new content, such as text, images, audio, or code, based on patterns learned from training data. Large Language Models (LLMs) are a prominent example, trained on vast amounts of text to predict and generate coherent language.

## Large Language Models
Large Language Models are neural networks, typically based on the Transformer architecture, that learn statistical relationships between words and phrases from massive text corpora. Once trained, they can generate text, answer questions, summarize documents, and perform many other language-related tasks.

## Embeddings
An embedding is a numeric vector representation of text (or other data) that captures semantic meaning, such that texts with similar meaning have vectors that are close together in vector space. Embeddings are commonly used to power semantic search, clustering, and recommendation systems.

## Retrieval-Augmented Generation (RAG)
Retrieval-Augmented Generation is a technique that combines information retrieval with text generation. Instead of relying solely on knowledge learned during training, a RAG system retrieves relevant chunks of external documents at query time and provides them as context to the language model, allowing it to generate answers grounded in specific, up-to-date, or proprietary information.

## Vector Databases
A vector database is a specialized data store optimized for storing and searching high-dimensional embedding vectors. Vector databases such as ChromaDB, Pinecone, and FAISS support similarity search, which finds the stored vectors most similar to a given query vector, typically using metrics like cosine similarity or Euclidean distance.

## Prompt Engineering
Prompt engineering is the practice of carefully designing the instructions given to a language model to guide its output toward a desired format, tone, or level of accuracy. In RAG systems, prompt engineering is used to instruct the model to rely only on retrieved context and to avoid fabricating information that is not present in the source documents.
