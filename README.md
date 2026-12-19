# pdqhash-python

Python bindings and CLI for the PDQ perceptual image hash released by Meta ThreatExchange. The Python bindings are licensed under the MIT license, and the bundled PDQ C++ reference implementation carries its own BSD-style license in `ThreatExchange/pdq/LICENSE.txt`.

## Installation

Install the core NumPy bindings:

```bash
pip install pdqhash
```

Install with `Pillow` image-decoding support for the `pdq` command-line tool:

```bash
pip install "pdqhash[cli]"
```

## Python Usage

```python
import cv2
import pdqhash

image = cv2.imread("tests/images/image1.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
hash_vector, quality = pdqhash.compute(image)

# Compute all 8 dihedral rotations and flips in one pass:
# [ORIGINAL, ROTATE90, ROTATE180, ROTATE270, FLIPX, FLIPY, FLIPPLUS1, FLIPMINUS1]
hash_vectors, quality = pdqhash.compute_dihedral(image)

# Compute floating-point DCT surface values prior to median quantization:
hash_vector_float, quality = pdqhash.compute_float(image)

# Resample images larger than 512px in either dimension to 512x512
# first, like the C++ pdq-photo-hasher does, to get the same hashes
# for the same pixels. All three functions accept resample=True.
hash_vector, quality = pdqhash.compute(image, resample=True)
```

## Command-Line Interface (`pdq`)

`pdq` prints the 64-character hex digest of an image. `-q` appends the quality score (0-100), and `-d` prints the digests of the 8 dihedral rotations:

```console
$ pdq tests/images/image1.jpg
162f64caf95043b9bf2f3ac6da528c7e0083d95066add369e299a1709d723c8f

$ pdq -q tests/images/image1.jpg
162f64caf95043b9bf2f3ac6da528c7e0083d95066add369e299a1709d723c8f,100

$ pdq -dq tests/images/image1.jpg
162f64caf95043b9bf2f3ac6da528c7e0083d95066add369e299a1709d723c8f,100 ORIGINAL
2b56cd876c2c51bc0f4136dc9e18c7a954a998a99936ccb1d93972decd836746,100 ROTATE90
437a8e60ec05e903ee7a902c8f0726d455d673fa33f869c3b7cc0bdac027b625,100 ROTATE180
7e03472d3978fb165a149476cb6d6d0301fc3203cc63761b8c6cd8749ad6cdec,100 ROTATE270
162fdb35b150bc56bb2fc539da527381008326af66ad3c9662995e8f9572c370,100 FLIPX
437a719fa40516ecea7a6f938f05d92b55d68c0531f8963c37ccf425c02749da,100 FLIPY
2b5e72786c2dae532f43c9239e38385654a967569936334ed9398d21cf8398b9,100 FLIPPLUS1
7e0bb8d2397904e97a146b89cb6d92fc01fcc9fccc6389e48c6c278b9ad63213,100 FLIPMINUS1
```

For an image with a quality below 50, `pdq` prints no digest and exits with status 3. `-l` prints the digest anyway. A missing or unreadable file exits with status 2:

```console
$ pdq low_quality.png
image quality is too low (0)

$ pdq -lq low_quality.png
000000002c4b11342c4b2c4b0000554b00002c4b113411342c4b585e2c4b017e,0

$ pdq missing.png
file not found: missing.png
```

## Contributing

- Initialize a local `.venv` development environment using `make init`.
- Run the test suite using `make test`.
- Build source and wheel distributions locally using `make package`.

## Publishing New Versions

1. Update the version string in `pdqhash/_version.py`.
2. Tag the release commit (for example, `v0.2.9`) and push to GitHub.
3. Trigger the `pdqhash-python CI/CD` workflow in GitHub Actions.
4. Download the merged `dist` artifact containing Windows, macOS, `manylinux`, and sdist packages and upload with `twine upload dist/*`.
