//go:build !(amd64 || arm64) || purego

package reedsolomon

var simdKernels [maxOutputsPerPass + 1]simdKernel

// simdKernelsNT is empty: non-temporal kernels exist only for amd64.
var simdKernelsNT [maxOutputsPerPass + 1]simdKernel

const hasSIMD = false
