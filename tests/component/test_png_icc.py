import zlib

import cv2
import numpy as np
import pytest
from PIL import ImageCms

from hoshicore.component.exif import ExifData, _name_png_icc, read_exif_data
from hoshicore.component.image_io import save_img


def _chunks(data):
    pos = 8
    while pos < len(data):
        size = int.from_bytes(data[pos:pos + 4], 'big')
        end = pos + 12 + size
        assert end <= len(data)
        assert zlib.crc32(data[pos + 4:end - 4]) == int.from_bytes(data[end - 4:end], 'big')
        yield data[pos + 4:pos + 8], data[pos + 8:end - 4]
        pos = end


@pytest.mark.parametrize('shape,dtype', [((19, 37, 3), np.uint8), ((19, 37, 3), np.uint16),
                                         ((19, 37), np.uint16)])
@pytest.mark.parametrize('odd_length', [False, True])
def test_png_icc_name_and_lossless_metadata(tmp_path, shape, dtype, odd_length):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    if odd_length:
        # Preserve the supplied v4 payload, even with a non-aligned length.
        profile = (len(profile) + 1).to_bytes(4, 'big') + profile[4:] + b'\0'
    if len(shape) == 2:
        profile = profile[:16] + b'GRAY' + profile[20:]
    img = np.random.default_rng(275).integers(0, np.iinfo(dtype).max + 1, shape, dtype=dtype)
    path = str(tmp_path / 'output.png')
    save_img(path, img, png_compressing=7, exif=ExifData({'Exif.Image.Make': 'HNW'}, profile))
    data = (tmp_path / 'output.png').read_bytes()
    chunks = list(_chunks(data))
    name, compressed = dict(chunks)[b'iCCP'].split(b'\0', 1)
    assert name and compressed[0] == 0
    assert zlib.decompress(compressed[1:]) == profile
    assert read_exif_data(path).exif['Exif.Image.Make'] == 'HNW'
    original = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 7])[1].tobytes()
    assert [v for k, v in chunks if k == b'IDAT'] == [v for k, v in _chunks(original) if k == b'IDAT']
    encoded = np.frombuffer(data, np.uint8)
    np.testing.assert_array_equal(cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED), img, strict=True)
    if len(shape) == 3 and not odd_length:
        _, types, metadata = cv2.imdecodeWithMetadata(encoded, flags=cv2.IMREAD_UNCHANGED)
        assert dict(zip(types, metadata))[cv2.IMAGE_METADATA_ICCP].tobytes() == profile


def test_name_only_empty_png_icc_keyword():
    png = cv2.imencode('.png', np.zeros((2, 2), np.uint8))[1].tobytes()

    def with_name(name):
        chunk = b'iCCP' + name + b'\0\0' + zlib.compress(b'profile')
        encoded = (len(chunk) - 4).to_bytes(4, 'big') + chunk + zlib.crc32(chunk).to_bytes(4, 'big')
        return png[:33] + encoded + png[33:]  # after IHDR

    assert _name_png_icc(with_name(b'')) == with_name(b'ICC Profile')
    for unchanged in (png, with_name(b'Existing'), png[:14], b'other format'):
        assert _name_png_icc(unchanged) is unchanged
