//go:build !(amd64 || arm64) || purego

package reedsolomon

var simdKernels [maxOutputsPerPass + 1]simdKernel

const hasSIMD = false
