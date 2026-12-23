# distutils: language = c++
# cython: language_level=3
# cython: language=c++

import numpy as np
cimport numpy as np
cimport cython

# pdq/cpp/io/pdqio.cpp squashes images over this size in either dimension to this square
cdef enum:
    RESAMPLE_DIMS = 512

cdef extern from "patches.h":
    pass

cdef extern from "pdq/cpp/common/pdqhashtypes.cpp" namespace "facebook::pdq::hashing":
    cdef struct Hash256:
        unsigned short w[16]


cdef extern from "pdq/cpp/hashing/pdqhashing.cpp" namespace "facebook::pdq::hashing":
    const int MIN_HASHABLE_DIM

    void pdqHash256FromFloatLuma(
        float* fullBuffer1,
        float* fullBuffer2,
        int numRows,
        int numCols,
        float buffer64x64[64][64],
        float buffer16x64[16][64],
        float buffer16x16[16][16],
        Hash256& hash_value,
        int& quality
    )

cdef extern from "pdq/cpp/hashing/pdqhashing.cpp" namespace "facebook::pdq::hashing":
    void pdqFloat256FromFloatLuma(
        float* fullBuffer1,
        float* fullBuffer2,
        int numRows,
        int numCols,
        float buffer64x64[64][64],
        float buffer16x64[16][64],
        float output_buffer16x16[16][16],
        int& quality
    )

cdef extern from "pdq/cpp/hashing/pdqhashing.cpp" namespace "facebook::pdq::hashing":
    void pdqDihedralHash256esFromFloatLuma(
        float* fullBuffer1,
        float* fullBuffer2,
        int numRows,
        int numCols,
        float buffer64x64[64][64],
        float buffer16x64[16][64],
        float buffer16x16[16][16],
        float buffer16x16Aux[16][16],
        Hash256* hashptrOriginal,
        Hash256* hashptrRotate90,
        Hash256* hashptrRotate180,
        Hash256* hashptrRotate270,
        Hash256* hashptrFlipX,
        Hash256* hashptrFlipY,
        Hash256* hashptrFlipPlus1,
        Hash256* hashptrFlipMinus1,
        int& quality
    )

cdef extern from "pdq/cpp/downscaling/downscaling.cpp" namespace "facebook::pdq::downscaling":
    int computeJaroszFilterWindowSize(int oldDimension, int newDimension)

cdef extern from "pdq/cpp/hashing/torben.cpp" namespace "facebook::pdq::hashing":
    float torben(float m[], int n)

def hash_to_vector(hash_value):
    return np.array([(hash_value[(k & 255) >> 4] >> (k & 15)) & 1 for k in range(256)])[::-1]

@cython.boundscheck(False)
@cython.wraparound(False)
@cython.cdivision(True)
cdef np.ndarray[np.uint8_t, ndim=3, mode="c"] _resample(
    np.ndarray[np.uint8_t, ndim=3] image
):
    # Matches CImg's nearest-neighbor resize: output index i takes source floor(i * size / 512)
    cdef Py_ssize_t rows = image.shape[0]
    cdef Py_ssize_t cols = image.shape[1]
    cdef np.ndarray[np.uint8_t, ndim=3, mode="c"] out = np.empty(
        (RESAMPLE_DIMS, RESAMPLE_DIMS, 3), dtype=np.uint8
    )
    cdef Py_ssize_t i, j, k, r, c
    for i in range(RESAMPLE_DIMS):
        r = i * rows // RESAMPLE_DIMS
        for j in range(RESAMPLE_DIMS):
            c = j * cols // RESAMPLE_DIMS
            for k in range(3):
                out[i, j, k] = image[r, c, k]
    return out

cdef np.ndarray[float, ndim=2, mode="c"] _to_contiguous_luma(
    np.ndarray[np.uint8_t, ndim=3] image, bint resample
):
    if image.shape[0] <= 0 or image.shape[1] <= 0 or image.shape[2] < 3:
        raise ValueError("Expected non-empty 3D image array with at least 3 channels")
    if resample and (image.shape[0] > RESAMPLE_DIMS or image.shape[1] > RESAMPLE_DIMS):
        image = _resample(image)
    return np.ascontiguousarray(
        image[:, :, 0] * 0.299 + image[:, :, 1] * 0.587 + image[:, :, 2] * 0.114,
        dtype=np.float32,
    )

def compute(np.ndarray[np.uint8_t, ndim=3] image, bint resample=False):
    cdef np.ndarray[float, ndim=2, mode="c"] gray = _to_contiguous_luma(image, resample)
    cdef int numRows = <int>gray.shape[0]
    cdef int numCols = <int>gray.shape[1]
    cdef np.ndarray[float, ndim=2, mode="c"] placeholder = np.zeros((numRows, numCols), dtype=np.float32, order="C")
    cdef Hash256 hash_value
    cdef int quality = 0
    cdef float buffer64x64[64][64]
    cdef float buffer16x64[16][64]
    cdef float buffer16x16[16][16]
    cdef float* fullBuffer1 = &gray[0, 0]
    cdef float* fullBuffer2 = &placeholder[0, 0]
    pdqHash256FromFloatLuma(
        fullBuffer1,
        fullBuffer2,
        numRows,
        numCols,
        buffer64x64,
        buffer16x64,
        buffer16x16,
        hash_value,
        quality
    )

    return hash_to_vector(hash_value.w), quality

def compute_float(np.ndarray[np.uint8_t, ndim=3] image, bint resample=False):
    cdef np.ndarray[float, ndim=2, mode="c"] gray = _to_contiguous_luma(image, resample)
    cdef int numRows = <int>gray.shape[0]
    cdef int numCols = <int>gray.shape[1]
    # pdqFloat256FromFloatLuma lacks the size check of the two hash functions.
    if numRows < MIN_HASHABLE_DIM or numCols < MIN_HASHABLE_DIM:
        return np.zeros(256), 0
    cdef np.ndarray[float, ndim=2, mode="c"] placeholder = np.zeros((numRows, numCols), dtype=np.float32, order="C")
    cdef int quality = 0
    cdef float buffer64x64[64][64]
    cdef float buffer16x64[16][64]
    cdef float buffer16x16[16][16]
    cdef float* fullBuffer1 = &gray[0, 0]
    cdef float* fullBuffer2 = &placeholder[0, 0]
    pdqFloat256FromFloatLuma(
        fullBuffer1,
        fullBuffer2,
        numRows,
        numCols,
        buffer64x64,
        buffer16x64,
        buffer16x16,
        quality)
    return np.array(buffer16x16).flatten()[::-1], quality

def compute_dihedral(np.ndarray[np.uint8_t, ndim=3] image, bint resample=False):
    cdef np.ndarray[float, ndim=2, mode="c"] gray = _to_contiguous_luma(image, resample)
    cdef int numRows = <int>gray.shape[0]
    cdef int numCols = <int>gray.shape[1]
    cdef np.ndarray[float, ndim=2, mode="c"] placeholder = np.zeros((numRows, numCols), dtype=np.float32, order="C")
    cdef Hash256 hashptrOriginal
    cdef Hash256 hashptrRotate90
    cdef Hash256 hashptrRotate180
    cdef Hash256 hashptrRotate270
    cdef Hash256 hashptrFlipX
    cdef Hash256 hashptrFlipY
    cdef Hash256 hashptrFlipPlus1
    cdef Hash256 hashptrFlipMinus1
    cdef int quality = 0
    cdef float buffer64x64[64][64]
    cdef float buffer16x64[16][64]
    cdef float buffer16x16[16][16]
    cdef float buffer16x16Aux[16][16]
    cdef float* fullBuffer1 = &gray[0, 0]
    cdef float* fullBuffer2 = &placeholder[0, 0]
    pdqDihedralHash256esFromFloatLuma(
            fullBuffer1,
            fullBuffer2,
            numRows,
            numCols,
            buffer64x64,
            buffer16x64,
            buffer16x16,
            buffer16x16Aux,
            &hashptrOriginal,
            &hashptrRotate90,
            &hashptrRotate180,
            &hashptrRotate270,
            &hashptrFlipX,
            &hashptrFlipY,
            &hashptrFlipPlus1,
            &hashptrFlipMinus1,
            quality
        )
    return [
        hash_to_vector(hashptrOriginal.w),
        hash_to_vector(hashptrRotate90.w),
        hash_to_vector(hashptrRotate180.w),
        hash_to_vector(hashptrRotate270.w),
        hash_to_vector(hashptrFlipX.w),
        hash_to_vector(hashptrFlipY.w),
        hash_to_vector(hashptrFlipPlus1.w),
        hash_to_vector(hashptrFlipMinus1.w)
    ], quality
