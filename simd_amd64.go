//go:build amd64 && !purego

package reedsolomon

// AVX2 kernels, generated into simd_amd64.s by gen_simd.go. mulAddAVX2xN
// computes N output shards in one pass; see gen_simd.go for the contract.

//go:noescape
func mulAddAVX2x1(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddAVX2x2(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddAVX2x3(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddAVX2x4(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

// Non-temporal variants: same contract, but each output must be 32-byte
// aligned at off. They bypass the cache when writing outputs.

//go:noescape
func mulAddAVX2NTx1(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddAVX2NTx2(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddAVX2NTx3(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

//go:noescape
func mulAddAVX2NTx4(tables []byte, inputs [][]byte, outs [][]byte, off, n int)

var simdKernelsNT = [maxOutputsPerPass + 1]simdKernel{nil, mulAddAVX2NTx1, mulAddAVX2NTx2, mulAddAVX2NTx3, mulAddAVX2NTx4}

func cpuid(eaxArg, ecxArg uint32) (eax, ebx, ecx, edx uint32)

func xgetbv() (eax, edx uint32)

var simdKernels = [maxOutputsPerPass + 1]simdKernel{nil, mulAddAVX2x1, mulAddAVX2x2, mulAddAVX2x3, mulAddAVX2x4}

// hasSIMD reports whether the CPU and OS support AVX2.
var hasSIMD = detectAVX2()

func detectAVX2() bool {
	maxID, _, _, _ := cpuid(0, 0)
	if maxID < 7 {
		return false
	}
	_, _, ecx1, _ := cpuid(1, 0)
	const osxsave, avx = 1 << 27, 1 << 28
	if ecx1&osxsave == 0 || ecx1&avx == 0 {
		return false
	}
	// The OS must save the XMM and YMM registers on context switches.
	if eax, _ := xgetbv(); eax&6 != 6 {
		return false
	}
	_, ebx7, _, _ := cpuid(7, 0)
	return ebx7&(1<<5) != 0
}
