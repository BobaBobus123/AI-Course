import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app import index, llm


class ResourceCacheTests(unittest.TestCase):
    def setUp(self):
        index.load_index.cache_clear()
        llm._create_client.cache_clear()

    def tearDown(self):
        index.load_index.cache_clear()
        llm._create_client.cache_clear()

    def test_model_client_is_created_once(self):
        client = object()
        with (
            patch.dict(os.environ, {"LLM_API_KEY": "test-key"}),
            patch.object(llm, "OpenAI", return_value=client) as factory,
        ):
            self.assertIs(llm._create_client(), client)
            self.assertIs(llm._create_client(), client)

        factory.assert_called_once()

    def test_vector_index_is_loaded_once_until_rebuilt(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            index_file = root / "vector_index.npy"
            metadata_file = root / "chunks_meta.json"
            chunks = [{"source": "test.md", "metadata": {}, "text": "first"}]
            np.save(index_file, np.array([[1.0, 0.0]], dtype=np.float32))
            metadata_file.write_text(
                json.dumps({"model_name": "test-model", "chunks": chunks}),
                encoding="utf-8",
            )

            with (
                patch.object(index, "INDEX_FILE", index_file),
                patch.object(index, "METADATA_FILE", metadata_file),
                patch.object(index, "MODEL_NAME", "test-model"),
                patch.object(index.np, "load", wraps=np.load) as load,
            ):
                first = index.load_index()
                second = index.load_index()

            load.assert_called_once_with(index_file)
            self.assertIs(first[0], second[0])
            self.assertIs(first[1], second[1])


if __name__ == "__main__":
    unittest.main()
