import pytest
from requests import Response
from src.generator import utf8_lines, LLMError
from src.preprocessing import clean_text, preprocess_documents


def test_encoding():
    text = "\u201cWe\u2019re\u201d\u2014 \u0dc3\u0dd2\u0d82\u0dc4\u0dbd \u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u200d"
    assert clean_text(text) == text
    assert clean_text("\ufb01le hy-\nphen") == "file hyphen"
    bad = text[:7].encode().decode("latin1")
    record = preprocess_documents([dict(text=bad)])[0]
    assert record["original_text"] == bad and record["text"] == text[:7]
    response = Response()
    response.encoding = "ISO-8859-1"
    response.iter_content = lambda **kwargs: iter(bytes([b]) for b in (text + "\n").encode())
    assert list(utf8_lines(response)) == [text]
    response.iter_content = lambda **kwargs: iter([b"\xff\n"])
    with pytest.raises(LLMError):
        list(utf8_lines(response))
