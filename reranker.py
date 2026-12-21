from sentence_transformers import CrossEncoder


# Load reranking model
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank(query, chunks):

    pairs = []

    for chunk in chunks:
        pairs.append(
            [query, chunk]
        )

    scores = model.predict(pairs)

    ranked_results = sorted(
        zip(scores, chunks),
        reverse=True
    )

    return ranked_results