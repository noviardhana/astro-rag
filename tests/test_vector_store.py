import numpy as np
import pytest
from langchain_core.documents import Document

from astro_rag.vector_store import CollectionMissing, get_collection, indexed_keys, store_to_chroma


def doc(bibcode, section, text="x"):
    return Document(page_content=text, metadata={"bibcode": bibcode, "section": section, "year": 2000,
                                                  "title": "t", "topic": "cosmology",
                                                  "embedding": np.ones(4, dtype=np.float32)})


def test_ids_per_section_and_indexed_keys(tmp_path):
    chunks = [doc("A", "abstract"), doc("A", "abstract"), doc("A", "fulltext"), doc("B", "abstract")]
    col = store_to_chroma(chunks, persist_path=tmp_path, collection_name="test_col")
    assert sorted(col.get()["ids"]) == ["A::a0", "A::a1", "A::f0", "B::a0"]
    assert indexed_keys(col) == {("A", "abstract"), ("A", "fulltext"), ("B", "abstract")}

    # adding only new pairs without reset keeps the old ones
    col = store_to_chroma([doc("C", "abstract")], persist_path=tmp_path, collection_name="test_col", reset=False)
    assert col.count() == 5


def test_missing_collection_raises_specific_error(tmp_path):
    with pytest.raises(CollectionMissing):
        get_collection("nope", tmp_path)
