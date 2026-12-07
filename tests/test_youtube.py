import pytest

from clipper.errors import InvalidURLError
from clipper.youtube import canonical_url, is_youtube_url, parse_video_id

VIDEO_ID = "dQw4w9WgXcQ"


@pytest.mark.parametrize(
    "value",
    [
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://youtube.com/watch?v={VIDEO_ID}&t=42s",
        f"http://m.youtube.com/watch?v={VIDEO_ID}",
        f"https://music.youtube.com/watch?v={VIDEO_ID}&feature=share",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?si=abc123&t=10",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}?autoplay=1",
        f"https://www.youtube.com/live/{VIDEO_ID}",
        f"https://www.youtube-nocookie.com/embed/{VIDEO_ID}",
        f"youtube.com/watch?v={VIDEO_ID}",
        f"  https://www.youtube.com/watch?v={VIDEO_ID}  ",
        VIDEO_ID,
    ],
)
def test_accepts_common_youtube_shapes(value):
    assert parse_video_id(value) == VIDEO_ID


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "https://vimeo.com/123456",
        "https://www.youtube.com/",
        "https://www.youtube.com/watch?list=PL123",
        "https://www.youtube.com/watch?v=tooshort",
        "https://www.youtube.com/watch?v=waytoolongvideoid",
        "https://www.youtube.com/playlist?list=PL123",
        "https://evil-youtube.com/watch?v=dQw4w9WgXcQ",
        "ftp://youtube.com/watch?v=dQw4w9WgXcQ",
        "not a url at all",
        "https://www.youtube.com/watch?v=abc def gh",
    ],
)
def test_rejects_non_video_input(value):
    with pytest.raises(InvalidURLError) as excinfo:
        parse_video_id(value)
    assert excinfo.value.message
    assert excinfo.value.code == "invalid_url"


def test_is_youtube_url_is_boolean_and_does_not_raise():
    assert is_youtube_url(f"https://youtu.be/{VIDEO_ID}")
    assert not is_youtube_url("https://example.com")


def test_canonical_url():
    assert canonical_url(VIDEO_ID) == f"https://www.youtube.com/watch?v={VIDEO_ID}"
