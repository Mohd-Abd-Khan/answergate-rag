"""Text normalisation.

The lab used NLTK: lowercase, strip punctuation, remove stopwords, lemmatise - and then
fed the result to both BM25 *and* the sentence-transformer. That is wrong for the second
one. Transformer embeddings are trained on natural sentences; stripping the function words
and mangling the morphology destroys exactly the structure the model reads. Lexical
matching wants the aggressive treatment, dense retrieval wants the text left alone.

So there are two functions here, applied to the two branches separately, and no NLTK at
all - which also removes the 36 MB nltk_data folder and its download step from deployment.
"""
import re

PLACEHOLDER = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")


def surface(text):
    """Readable form for embeddings, reranking and display.

    Placeholders like {{Order Number}} become plain words. Left as braces they give the
    lexical branch a punctuation token to match on that appears in every query and every
    document - an artefact of the dataset, not a signal.
    """
    return re.sub(r"\s+", " ", PLACEHOLDER.sub(lambda m: m.group(1).lower(), str(text))).strip()


def normalise(text):
    """Lexical form for BM25 and for cache keys. One path for documents and queries."""
    t = surface(text).replace("\u2019", "'")
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z0-9'\s]", " ", t.lower())
    return re.sub(r"\s+", " ", t).strip()
