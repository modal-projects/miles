import pytest

# Only an SGLang build that serves Ergo ships its tokenizer.
pytest.importorskip("sglang.srt.tokenizer.ergo_tokenizer")


def test_train_tokenizer_resolves_its_sglang_imports():
    from sglang.srt.tokenizer.ergo_tokenizer import ErgoTokenizer

    from miles_plugins.models.ergo.tokenizer import ErgoTrainTokenizer

    assert issubclass(ErgoTrainTokenizer, ErgoTokenizer)
