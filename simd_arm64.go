//go:build arm64 && !purego

package reedsolomon

// NEON kernels, generated into simd_arm64.s by gen_simd.go. mulAddNEONxN
// computes N output shards in one pass; see gen_simd.go for the contract.

//go:noescape
func mulAddNEONx1(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddNEONx2(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddNEONx3(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddNEONx4(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

var simdKernels = [maxOutputsPerPass + 1]simdKernel{nil, mulAddNEONx1, mulAddNEONx2, mulAddNEONx3, mulAddNEONx4}

// hasSIMD is always true: NEON (Advanced SIMD) is mandatory on arm64.
// simdKernelsNT is empty: non-temporal kernels exist only for amd64.
var simdKernelsNT [maxOutputsPerPass + 1]simdKernel

const hasSIMD = true
