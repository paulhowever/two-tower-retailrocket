"""The one-thread limit of faiss must also hold in worker threads, where a web server searches."""

from concurrent.futures import ThreadPoolExecutor

import faiss
import numpy as np

from twotower.index import faiss_index
from twotower.index.faiss_index import FaissIndex


def test_search_limits_faiss_threads_in_a_worker_thread():
    vectors = np.eye(4, dtype=np.float32)
    index = FaissIndex.build(vectors, np.arange(1, 5))

    def search_after_reset():
        faiss.omp_set_num_threads(4)  # a new thread starts with the library default, not our limit
        index.search(vectors[:1], 2)
        return faiss.omp_get_max_threads()

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(search_after_reset).result() == faiss_index.FAISS_THREADS
